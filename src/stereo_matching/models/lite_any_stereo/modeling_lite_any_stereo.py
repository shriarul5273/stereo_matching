"""
Lite Any Stereo V2 (LAS2).

Network code adapted from https://github.com/TomTomTommi/LiteAnyStereo
(MIT licence, see the LICENSE file beside this module).
"""

from functools import partial
from typing import List, Union

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from ...loading import load_checkpoint, load_weights
from ...modeling_utils import BaseStereoModel
from .configuration_lite_any_stereo import _LAS_VARIANT_MAP, LiteAnyStereoConfig


class BasicConv2d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=0,
        bias=False,
        norm_layer=None,
        act_layer=None,
        **kwargs,
    ):
        super(BasicConv2d, self).__init__()
        layers = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=bias,
                **kwargs,
            )
        ]
        if norm_layer is not None:
            layers.append(norm_layer(out_channels))
        if act_layer is not None:
            layers.append(act_layer())

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        x = self.block(x)
        return x


class BasicDeconv2d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        bias=False,
        norm_layer=None,
        act_layer=None,
        **kwargs,
    ):
        super(BasicDeconv2d, self).__init__()
        layers = [
            nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=bias,
                **kwargs,
            )
        ]
        if norm_layer is not None:
            layers.append(norm_layer(out_channels))
        if act_layer is not None:
            layers.append(act_layer())

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        x = self.block(x)
        return x


class FPNLayer(nn.Module):
    def __init__(self, chan_low, chan_high):
        super().__init__()
        self.deconv = BasicDeconv2d(
            chan_low,
            chan_high,
            kernel_size=4,
            stride=2,
            padding=1,
            norm_layer=nn.BatchNorm2d,
            act_layer=partial(nn.LeakyReLU, negative_slope=0.2, inplace=True),
        )

        self.conv = BasicConv2d(
            chan_high * 2,
            chan_high,
            kernel_size=3,
            padding=1,
            norm_layer=nn.BatchNorm2d,
            act_layer=partial(nn.LeakyReLU, negative_slope=0.2, inplace=True),
        )

    def forward(self, low, high):
        low = self.deconv(low)
        feat = torch.cat([high, low], 1)
        feat = self.conv(feat)
        return feat


def disparity_regression(x, maxdisp):
    assert len(x.shape) == 4
    disp_values = torch.arange(0, maxdisp, dtype=x.dtype, device=x.device)
    disp_values = disp_values.view(1, maxdisp, 1, 1)
    return torch.sum(x * disp_values, 1, keepdim=True)


def build_gwc_volume_fast(refimg_fea, targetimg_fea, maxdisp, num_groups):
    B, C, H, W = refimg_fea.shape
    assert C % num_groups == 0
    channels_per_group = C // num_groups

    ref_volume = refimg_fea.unsqueeze(2).expand(B, C, maxdisp, H, W)
    padded_target = F.pad(targetimg_fea, (maxdisp - 1, 0, 0, 0))
    unfolded_target = padded_target.unfold(3, W, 1)
    target_volume = torch.flip(unfolded_target, [3]).permute(0, 1, 3, 2, 4)

    ref_volume = ref_volume.view(B, num_groups, channels_per_group, maxdisp, H, W)
    target_volume = target_volume.view(B, num_groups, channels_per_group, maxdisp, H, W)
    volume = (ref_volume * target_volume).mean(dim=2)
    return volume.contiguous()


def build_correlation_volume(left_feature, right_feature, max_disp):
    B, C, H, W = left_feature.shape

    left_volume = left_feature.unsqueeze(2).expand(B, C, max_disp, H, W)
    padded_right = F.pad(right_feature, (max_disp - 1, 0, 0, 0))
    unfolded_right = padded_right.unfold(3, W, 1)  # (B, C, H, max_disp, W)
    right_volume = torch.flip(unfolded_right, [3]).permute(0, 1, 3, 2, 4)

    cost_volume = (left_volume * right_volume).mean(dim=1)
    return cost_volume.contiguous()


def context_upsample(depth_low, up_weights):
    b, c, h, w = depth_low.shape

    depth_unfold = F.unfold(depth_low.reshape(b, c, h, w), 3, 1, 1).reshape(b, -1, h, w)
    depth_unfold = F.interpolate(depth_unfold, (h * 4, w * 4), mode="nearest").reshape(
        b, 9, h * 4, w * 4
    )

    depth = torch.sum(depth_unfold * up_weights, dim=1, keepdim=True)

    return depth


FASTERNET_T0_MODEL = "fasternet_t0"


LAS2_FEATURE_CHANNELS = [40, 80, 160, 320]


class FeatureNetFasterNet(nn.Module):
    """FasterNet feature pyramid used by the simplified LAS2 release model."""

    def __init__(self, pretrained=True):
        super().__init__()

        self.backbone = timm.create_model(
            FASTERNET_T0_MODEL,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )

        self.feature_channels = list(self.backbone.feature_info.channels())
        if self.feature_channels != LAS2_FEATURE_CHANNELS:
            raise ValueError(
                f"Expected {FASTERNET_T0_MODEL} channels {LAS2_FEATURE_CHANNELS}, "
                f"got {self.feature_channels}"
            )

        channels = self.feature_channels
        self.fpn_layer4 = FPNLayer(channels[3], channels[2])
        self.fpn_layer3 = FPNLayer(channels[2], channels[1])
        self.fpn_layer2 = FPNLayer(channels[1], channels[0])

        self.out_conv = BasicConv2d(
            channels[0],
            channels[0],
            kernel_size=3,
            padding=1,
            padding_mode="replicate",
            norm_layer=nn.InstanceNorm2d,
        )

    def forward(self, images):
        c2, c3, c4, c5 = self.backbone(images)

        p4 = self.fpn_layer4(c5, c4)
        p3 = self.fpn_layer3(p4, c3)
        p2 = self.fpn_layer2(p3, c2)
        p2 = self.out_conv(p2)

        return [p2, p3, p4, c5]


class Aggregation(nn.Module):
    def __init__(self, in_channels, left_att, blocks, expanse_ratio, backbone_channels):
        super(Aggregation, self).__init__()

        self.left_att = left_att
        self.expanse_ratio = expanse_ratio

        conv0 = [
            FasterNetResidual(
                in_channels, in_channels, stride=1, mlp_ratio=self.expanse_ratio
            )
            for _ in range(blocks[0])
        ]
        self.conv0 = nn.Sequential(*conv0)

        self.conv1 = FasterNetResidual(
            in_channels, in_channels * 2, stride=2, mlp_ratio=self.expanse_ratio
        )
        conv2_add = [
            FasterNetResidual(
                in_channels * 2, in_channels * 2, stride=1, mlp_ratio=self.expanse_ratio
            )
            for _ in range(blocks[1] - 1)
        ]
        self.conv2 = nn.Sequential(*conv2_add)

        self.conv3 = FasterNetResidual(
            in_channels * 2, in_channels * 4, stride=2, mlp_ratio=self.expanse_ratio
        )
        conv4_add = [
            FasterNetResidual(
                in_channels * 4, in_channels * 4, stride=1, mlp_ratio=self.expanse_ratio
            )
            for _ in range(blocks[2] - 1)
        ]
        self.conv4 = nn.Sequential(*conv4_add)

        self.conv5 = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels * 4,
                in_channels * 2,
                3,
                padding=1,
                output_padding=1,
                stride=2,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels * 2),
        )

        self.conv6 = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels * 2,
                in_channels,
                3,
                padding=1,
                output_padding=1,
                stride=2,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
        )

        self.redir1 = FasterNetResidual(
            in_channels, in_channels, stride=1, mlp_ratio=self.expanse_ratio
        )
        self.redir2 = FasterNetResidual(
            in_channels * 2, in_channels * 2, stride=1, mlp_ratio=self.expanse_ratio
        )

        if self.left_att:
            self.att0 = AttentionModule(in_channels, backbone_channels[0])
            self.att2 = AttentionModule(in_channels * 2, backbone_channels[1])
            self.att4 = AttentionModule(in_channels * 4, backbone_channels[2])

    def forward(self, x, features_left):
        x = self.conv0(x)
        if self.left_att:
            x = self.att0(x, features_left[0])

        conv1 = self.conv1(x)
        conv2 = self.conv2(conv1)
        if self.left_att:
            conv2 = self.att2(conv2, features_left[1])

        conv3 = self.conv3(conv2)
        conv4 = self.conv4(conv3)
        if self.left_att:
            conv4 = self.att4(conv4, features_left[2])

        conv5 = F.relu(self.conv5(conv4) + self.redir2(conv2), inplace=True)
        conv6 = F.relu(self.conv6(conv5) + self.redir1(x), inplace=True)
        return conv6


class FasterNetResidual(nn.Module):
    def __init__(self, inp, oup, stride, mlp_ratio, n_div=4, act_layer=nn.GELU):
        super(FasterNetResidual, self).__init__()
        assert stride in [1, 2]

        if stride == 1 and inp == oup:
            self.proj = nn.Identity()
        else:
            self.proj = nn.Sequential(
                nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
                nn.BatchNorm2d(oup),
            )

        self.block = FasterNetBlock(
            oup, mlp_ratio=mlp_ratio, n_div=n_div, act_layer=act_layer
        )

    def forward(self, x):
        x = self.proj(x)
        return self.block(x)


class FasterNetBlock(nn.Module):
    def __init__(
        self, dim, mlp_ratio, n_div=4, act_layer=nn.GELU, layer_scale_init_value=0.0
    ):
        super(FasterNetBlock, self).__init__()
        hidden_dim = int(dim * mlp_ratio)

        self.spatial_mixing = PartialConv3(dim, n_div)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, 1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            act_layer(),
            nn.Conv2d(hidden_dim, dim, 1, bias=False),
        )

        if layer_scale_init_value > 0:
            self.layer_scale = nn.Parameter(
                layer_scale_init_value * torch.ones(dim), requires_grad=True
            )
        else:
            self.layer_scale = None

    def forward(self, x):
        shortcut = x
        x = self.spatial_mixing(x)
        x = self.mlp(x)
        if self.layer_scale is not None:
            x = self.layer_scale.view(1, -1, 1, 1) * x
        return shortcut + x


class PartialConv3(nn.Module):
    def __init__(self, dim, n_div=4):
        super(PartialConv3, self).__init__()
        self.dim_conv3 = dim // n_div
        self.dim_untouched = dim - self.dim_conv3
        self.partial_conv3 = nn.Conv2d(
            self.dim_conv3, self.dim_conv3, 3, 1, 1, bias=False
        )

    def forward(self, x):
        x1, x2 = torch.split(x, [self.dim_conv3, self.dim_untouched], dim=1)
        x1 = self.partial_conv3(x1)
        return torch.cat((x1, x2), dim=1)


class AttentionModule(nn.Module):
    def __init__(self, dim, img_feat_dim):
        super().__init__()
        self.conv0 = nn.Conv2d(img_feat_dim, dim, 1)

        self.conv0_1 = nn.Conv2d(dim, dim, (1, 7), padding=(0, 3), groups=dim)
        self.conv0_2 = nn.Conv2d(dim, dim, (7, 1), padding=(3, 0), groups=dim)

        self.conv1_1 = nn.Conv2d(dim, dim, (1, 11), padding=(0, 5), groups=dim)
        self.conv1_2 = nn.Conv2d(dim, dim, (11, 1), padding=(5, 0), groups=dim)

        self.conv2_1 = nn.Conv2d(dim, dim, (1, 21), padding=(0, 10), groups=dim)
        self.conv2_2 = nn.Conv2d(dim, dim, (21, 1), padding=(10, 0), groups=dim)

        self.conv3 = nn.Conv2d(dim, dim, 1)

    def forward(self, cost, x):
        attn = self.conv0(x)

        attn_0 = self.conv0_1(attn)
        attn_0 = self.conv0_2(attn_0)

        attn_1 = self.conv1_1(attn)
        attn_1 = self.conv1_2(attn_1)

        attn_2 = self.conv2_1(attn)
        attn_2 = self.conv2_2(attn_2)

        attn = attn + attn_0 + attn_1 + attn_2
        attn = self.conv3(attn)
        return attn * cost


LAS2_MODEL_SIZE_CONFIGS = {
    "s": {
        "blocks": [1, 2, 4],
        "expanse_ratio": 4,
    },
    "m": {
        "blocks": [4, 8, 16],
        "expanse_ratio": 4,
    },
    "l": {
        "blocks": [8, 16, 32],
        "expanse_ratio": 8,
    },
}


LAS2_AGGREGATION_CONFIG = {
    "in_channels": 48,
    "left_att": True,
}


def _aggregation_config(model_size):
    size_config = LAS2_MODEL_SIZE_CONFIGS[model_size]
    config = LAS2_AGGREGATION_CONFIG.copy()
    config["blocks"] = list(size_config["blocks"])
    config["expanse_ratio"] = size_config["expanse_ratio"]
    return config


class LiteAnyStereoV2(nn.Module):
    """LAS2 feed-forward model used by the S, M, and L release checkpoints."""

    def __init__(self, model_size="m", fnet_pretrained=False):
        super(LiteAnyStereoV2, self).__init__()
        self.model_size = model_size

        self.fnet_name = FASTERNET_T0_MODEL
        self.fnet = FeatureNetFasterNet(pretrained=fnet_pretrained)
        self.fnet_channels = self.fnet.feature_channels

        self.register_buffer(
            "image_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "image_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
            persistent=False,
        )

        self.cost_agg = Aggregation(
            backbone_channels=self.fnet_channels,
            **_aggregation_config(self.model_size),
        )
        self.aggregation_name = "fasternet"

        self.refine_1 = nn.Sequential(
            BasicConv2d(
                self.fnet_channels[0],
                self.fnet_channels[0],
                kernel_size=3,
                stride=1,
                padding=1,
                norm_layer=nn.InstanceNorm2d,
                act_layer=nn.LeakyReLU,
            ),
            BasicConv2d(
                self.fnet_channels[0],
                self.fnet_channels[0],
                kernel_size=3,
                stride=1,
                padding=1,
                norm_layer=nn.InstanceNorm2d,
                act_layer=nn.ReLU,
            ),
        )

        self.stem_2 = nn.Sequential(
            BasicConv2d(
                3,
                16,
                kernel_size=3,
                stride=2,
                padding=1,
                norm_layer=nn.BatchNorm2d,
                act_layer=nn.LeakyReLU,
            ),
            BasicConv2d(
                16,
                16,
                kernel_size=3,
                stride=1,
                padding=1,
                norm_layer=nn.BatchNorm2d,
                act_layer=nn.ReLU,
            ),
        )
        self.refine_2 = FPNLayer(self.fnet_channels[0], 16)
        self.refine_3 = BasicDeconv2d(16, 9, kernel_size=4, stride=2, padding=1)

    def normalize_image(self, img):
        """Normalize RGB images in 0-255 range using ImageNet statistics."""
        return ((img / 255.0 - self.image_mean) / self.image_std).contiguous()

    def forward(
        self,
        left,
        right,
        max_disp=192,
        test_mode=False,
        kd_mode=False,
        jetson_mode=False,
    ):
        del jetson_mode
        left = self.normalize_image(left)
        right = self.normalize_image(right)

        features_left = self.fnet(left)
        features_right = self.fnet(right)
        cost_volume = build_correlation_volume(
            features_left[0], features_right[0], max_disp // 4
        )
        cv = self.cost_agg(cost_volume, features_left)

        prob = F.softmax(cv, dim=1)
        disp = disparity_regression(prob, max_disp // 4)

        xspx = self.refine_1(features_left[0])
        xspx = self.refine_2(xspx, self.stem_2(left))
        xspx = self.refine_3(xspx)
        spx_pred = F.softmax(xspx, 1)
        disp_up = context_upsample(disp * 4.0, spx_pred.float())

        if test_mode:
            return disp_up

        disp_linear = F.interpolate(
            disp, left.shape[2:], mode="bilinear", align_corners=False
        )
        if kd_mode:
            return [disp_up, disp_linear * 4.0], features_left, features_right
        return [disp_up, disp_linear * 4.0]


H_BASE_MODEL_CONFIG = {
    "blocks": [4, 8, 16],
    "expanse_ratio": 4,
}


H_TAIL_CONFIG = {
    "hidden_dim": 64,
    "motion_corr_dim": 128,
    "motion_disp_dim": 32,
    "mask_inter_dim": 32,
    "mask_dim": 16,
    "stem_dim": 16,
    "spx_dim": 16,
    "spx_out_dim": 32,
}


def _sample_1d(img, x):
    """Sample a [N,C,1,W] tensor with pixel x coordinates shaped [N,1,K,1]."""
    _, _, height, width = img.shape
    assert height == 1
    xgrid = 2 * x / max(width - 1, 1) - 1
    ygrid = torch.zeros_like(xgrid)
    grid = torch.cat([xgrid, ygrid], dim=-1)
    return F.grid_sample(img, grid, mode="bilinear", align_corners=True)


class CombinedGeoEncodingVolume:
    def __init__(self, fmap1, fmap2, geo_volume, num_levels=2):
        self.num_levels = num_levels
        self.geo_volume_pyramid = []
        self.init_corr_pyramid = []

        init_corr = self.corr(fmap1, fmap2)
        batch, height, width, _, width2 = init_corr.shape
        batch, channels, disp, height, width = geo_volume.shape

        geo_volume = geo_volume.permute(0, 3, 4, 1, 2).reshape(
            batch * height * width, channels, 1, disp
        )
        init_corr = init_corr.view(batch * height * width, 1, 1, width2)

        self.geo_volume_pyramid.append(geo_volume)
        self.init_corr_pyramid.append(init_corr)
        for _ in range(self.num_levels - 1):
            geo_volume = F.avg_pool2d(geo_volume, [1, 2], stride=[1, 2])
            init_corr = F.avg_pool2d(init_corr, [1, 2], stride=[1, 2])
            self.geo_volume_pyramid.append(geo_volume)
            self.init_corr_pyramid.append(init_corr)

    def __call__(self, disp, coords, dx):
        batch, _, height, width = disp.shape
        outputs = []
        for level in range(self.num_levels):
            scale = 2**level
            disp_flat = disp.view(batch * height * width, 1, 1, 1) / scale
            dx_level = dx.to(device=disp.device, dtype=disp.dtype)

            geo_x = dx_level + disp_flat
            geo = _sample_1d(self.geo_volume_pyramid[level], geo_x)
            geo = geo.view(batch, height, width, -1)

            corr_x = (
                coords.view(batch * height * width, 1, 1, 1) / scale
                - disp_flat
                + dx_level
            )
            corr = _sample_1d(self.init_corr_pyramid[level], corr_x)
            corr = corr.view(batch, height, width, -1)

            outputs.append(geo)
            outputs.append(corr)

        return torch.cat(outputs, dim=-1).permute(0, 3, 1, 2).contiguous()

    @staticmethod
    def corr(fmap1, fmap2):
        batch, channels, height, width1 = fmap1.shape
        _, _, _, width2 = fmap2.shape
        corr = torch.einsum("bchw,bchv->bhwv", fmap1, fmap2) / channels
        return corr.view(batch, height, width1, 1, width2).to(fmap1.dtype)


class ContextNetSharedBackbone(nn.Module):
    def __init__(self, c04, hidden_dim):
        super().__init__()
        self.hidden_conv = nn.Conv2d(c04, hidden_dim, kernel_size=3, padding=1)
        self.input_conv = nn.Conv2d(c04, hidden_dim, kernel_size=3, padding=1)

    def forward(self, x4, x8=None, x16=None):
        return ([self.hidden_conv(x4), self.input_conv(x4)],)


class ChannelAttentionEnhancement(nn.Module):
    def __init__(self, channels, ratio=16):
        super().__init__()
        hidden = max(channels // ratio, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))


class SpatialAttentionExtractor(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))


class FasterNetConvEncoder(nn.Module):
    def __init__(self, dim, mlp_ratio=4, n_div=4):
        super().__init__()
        self.block = FasterNetBlock(
            dim, mlp_ratio=mlp_ratio, n_div=n_div, act_layer=nn.GELU
        )

    def forward(self, x):
        return self.block(x)


class DispHead(nn.Module):
    def __init__(self, input_dim, output_dim=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(input_dim, input_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            FasterNetConvEncoder(input_dim, mlp_ratio=4),
            FasterNetConvEncoder(input_dim, mlp_ratio=4),
            nn.Conv2d(input_dim, output_dim, kernel_size=3, padding=1),
        )

    def forward(self, x):
        return self.conv(x)


class Conv2x(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        deconv=False,
        concat=True,
        bn=True,
        relu=True,
        rem_channels=None,
        fused_channels=None,
    ):
        super().__init__()
        norm_layer = nn.BatchNorm2d if bn else None
        act_layer = nn.LeakyReLU if relu else None
        if deconv:
            self.conv1 = BasicDeconv2d(
                in_channels,
                out_channels,
                kernel_size=4,
                stride=2,
                padding=1,
                norm_layer=norm_layer,
                act_layer=act_layer,
            )
        else:
            self.conv1 = BasicConv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                norm_layer=norm_layer,
                act_layer=act_layer,
            )

        self.concat = concat
        rem_channels = out_channels if rem_channels is None else rem_channels
        conv2_in_channels = out_channels + rem_channels if concat else out_channels
        conv2_out_channels = (
            fused_channels
            if fused_channels is not None
            else (out_channels * 2 if concat else out_channels)
        )
        self.conv2 = BasicConv2d(
            conv2_in_channels,
            conv2_out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            norm_layer=norm_layer,
            act_layer=act_layer,
        )

    def forward(self, x, rem):
        x = self.conv1(x)
        if x.shape[-2:] != rem.shape[-2:]:
            x = F.interpolate(
                x, size=rem.shape[-2:], mode="bilinear", align_corners=False
            )
        if self.concat:
            x = torch.cat((x, rem), dim=1)
        else:
            x = x + rem
        return self.conv2(x)


class BasicMotionEncoder(nn.Module):
    def __init__(
        self,
        corr_levels,
        corr_radius,
        volume_dim,
        hidden_dim,
        motion_corr_dim,
        motion_disp_dim,
    ):
        super().__init__()
        corr_planes = corr_levels * (2 * corr_radius + 1) * (volume_dim + 1)
        self.convc1 = nn.Conv2d(corr_planes, motion_corr_dim, kernel_size=1)
        self.convc2 = nn.Conv2d(
            motion_corr_dim, motion_corr_dim, kernel_size=3, padding=1
        )
        self.convd1 = nn.Conv2d(1, motion_disp_dim, kernel_size=7, padding=3)
        self.convd2 = nn.Conv2d(
            motion_disp_dim, motion_disp_dim, kernel_size=3, padding=1
        )
        self.conv = nn.Conv2d(
            motion_disp_dim + motion_corr_dim, hidden_dim - 1, kernel_size=1
        )

    def forward(self, disp, corr):
        corr = F.relu(self.convc1(corr), inplace=True)
        corr = F.relu(self.convc2(corr), inplace=True)
        disp_feat = F.relu(self.convd1(disp), inplace=True)
        disp_feat = F.relu(self.convd2(disp_feat), inplace=True)
        out = F.relu(self.conv(torch.cat([corr, disp_feat], dim=1)), inplace=True)
        return torch.cat([out, disp], dim=1)


class RaftConvGRU(nn.Module):
    def __init__(self, hidden_dim, input_dim, kernel_size):
        super().__init__()
        padding = kernel_size // 2
        self.convz = nn.Conv2d(
            hidden_dim + input_dim, hidden_dim, kernel_size, padding=padding
        )
        self.convr = nn.Conv2d(
            hidden_dim + input_dim, hidden_dim, kernel_size, padding=padding
        )
        self.convq = nn.Conv2d(
            hidden_dim + input_dim, hidden_dim, kernel_size, padding=padding
        )

    def forward(self, h, x, hx):
        z = torch.sigmoid(self.convz(hx))
        r = torch.sigmoid(self.convr(hx))
        q = torch.tanh(self.convq(torch.cat([r * h, x], dim=1)))
        return (1 - z) * h + z * q


class SelectiveConvGRU(nn.Module):
    def __init__(self, hidden_dim, input_dim, small_kernel_size=1, large_kernel_size=3):
        super().__init__()
        self.conv0 = nn.Sequential(
            nn.Conv2d(input_dim, input_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.conv1 = nn.Sequential(
            nn.Conv2d(
                input_dim + hidden_dim, input_dim + hidden_dim, kernel_size=3, padding=1
            ),
            nn.ReLU(inplace=True),
        )
        self.small_gru = RaftConvGRU(hidden_dim, input_dim, small_kernel_size)
        self.large_gru = RaftConvGRU(hidden_dim, input_dim, large_kernel_size)

    def forward(self, att, h, x):
        x = self.conv0(x)
        hx = self.conv1(torch.cat([x, h], dim=1))
        return self.small_gru(h, x, hx) * att + self.large_gru(h, x, hx) * (1 - att)


class BasicSelectiveUpdateBlock(nn.Module):
    def __init__(
        self,
        corr_levels,
        corr_radius,
        volume_dim,
        hidden_dim,
        motion_corr_dim,
        motion_disp_dim,
        mask_inter_dim,
        mask_dim,
    ):
        super().__init__()
        self.encoder = BasicMotionEncoder(
            corr_levels,
            corr_radius,
            volume_dim,
            hidden_dim,
            motion_corr_dim,
            motion_disp_dim,
        )
        self.gru04 = SelectiveConvGRU(hidden_dim, hidden_dim * 2)
        self.disp_head = DispHead(hidden_dim)
        self.mask = nn.Sequential(
            nn.Conv2d(hidden_dim, mask_inter_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mask_inter_dim, mask_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, net, inp, corr, disp, att):
        motion_features = self.encoder(disp, corr)
        motion_features = torch.cat([inp[0], motion_features], dim=1)
        net[0] = self.gru04(att[0], net[0], motion_features)
        delta_disp = self.disp_head(net[0])
        mask_feat_4 = 0.25 * self.mask(net[0])
        return net, mask_feat_4, delta_disp


class LiteAnyStereoH(nn.Module):
    """LAS2-H release model with fixed public architecture settings."""

    def __init__(
        self,
        fnet_pretrained=False,
        valid_iters=4,
        corr_levels=2,
        corr_radius=4,
        cv_group=8,
        max_disp=192,
    ):
        super().__init__()
        tail_config = H_TAIL_CONFIG.copy()

        self.model_size = "h"
        self.base_model_size = "m"
        self.h_tail = "lite"
        self.tail_config = tail_config
        self.valid_iters = valid_iters
        self.corr_levels = corr_levels
        self.corr_radius = corr_radius
        self.hidden_dim = tail_config["hidden_dim"]
        self.cv_group = cv_group
        self.max_disp = max_disp
        self.mask_dim = tail_config["mask_dim"]

        self.fnet_name = FASTERNET_T0_MODEL
        self.fnet = FeatureNetFasterNet(pretrained=fnet_pretrained)
        self.fnet_channels = self.fnet.feature_channels
        if self.fnet_channels[0] % self.cv_group != 0:
            raise ValueError(
                f"First feature level has {self.fnet_channels[0]} channels, "
                f"which is not divisible by cv_group={self.cv_group}"
            )

        self.register_buffer(
            "image_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "image_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
            persistent=False,
        )
        dx = torch.arange(
            -self.corr_radius, self.corr_radius + 1, dtype=torch.float32
        ).reshape(1, 1, -1, 1)
        self.register_buffer("dx", dx, persistent=False)

        self.cost_agg = Aggregation(
            in_channels=self.max_disp // 4,
            left_att=True,
            blocks=list(H_BASE_MODEL_CONFIG["blocks"]),
            expanse_ratio=H_BASE_MODEL_CONFIG["expanse_ratio"],
            backbone_channels=self.fnet_channels,
        )
        self.aggregation_name = "fasternet"

        stem_dim = tail_config["stem_dim"]
        spx_dim = tail_config["spx_dim"]
        spx_out_dim = tail_config["spx_out_dim"]
        self.stem_2 = nn.Sequential(
            BasicConv2d(
                3,
                stem_dim,
                kernel_size=3,
                stride=2,
                padding=1,
                norm_layer=nn.InstanceNorm2d,
                act_layer=nn.LeakyReLU,
            ),
            BasicConv2d(
                stem_dim,
                stem_dim,
                kernel_size=3,
                stride=1,
                padding=1,
                norm_layer=nn.InstanceNorm2d,
                act_layer=nn.ReLU,
            ),
        )
        self.spx_2_gru = Conv2x(
            self.mask_dim,
            spx_dim,
            deconv=True,
            concat=True,
            bn=False,
            rem_channels=stem_dim,
            fused_channels=spx_out_dim,
        )
        self.spx_gru = nn.ConvTranspose2d(
            spx_out_dim, 9, kernel_size=4, stride=2, padding=1
        )

        self.cnet = ContextNetSharedBackbone(self.fnet_channels[0], self.hidden_dim)
        self.cam = ChannelAttentionEnhancement(self.hidden_dim)
        self.sam = SpatialAttentionExtractor()
        self.update_block = BasicSelectiveUpdateBlock(
            corr_levels=self.corr_levels,
            corr_radius=self.corr_radius,
            volume_dim=self.cv_group,
            hidden_dim=self.hidden_dim,
            motion_corr_dim=tail_config["motion_corr_dim"],
            motion_disp_dim=tail_config["motion_disp_dim"],
            mask_inter_dim=tail_config["mask_inter_dim"],
            mask_dim=self.mask_dim,
        )

    def normalize_image(self, img):
        return ((img / 255.0 - self.image_mean) / self.image_std).contiguous()

    def build_upsample_mask(self, mask_feat_4, stem_2x):
        xspx = self.spx_2_gru(mask_feat_4, stem_2x)
        xspx = self.spx_gru(xspx)
        return F.softmax(xspx, 1)

    def upsample_disp_with_mask(self, disp, spx_pred):
        return context_upsample(disp * 4.0, spx_pred.float())

    def upsample_disp(self, disp, mask_feat_4, stem_2x):
        return self.upsample_disp_with_mask(
            disp, self.build_upsample_mask(mask_feat_4, stem_2x)
        )

    def _prepare_context(self, features_left):
        cnet_list = list(
            self.cnet(features_left[0], features_left[1], features_left[2])
        )
        net_list = [torch.tanh(x[0]) for x in cnet_list]
        inp_list = [torch.relu(x[1]) for x in cnet_list]
        inp_list = [self.cam(x) * x for x in inp_list]
        att = [self.sam(x) for x in inp_list]
        return net_list, inp_list, att

    def forward(
        self,
        left,
        right,
        max_disp=None,
        iters=None,
        test_mode=False,
        kd_mode=False,
        jetson_mode=False,
    ):
        del jetson_mode
        max_disp = self.max_disp if max_disp is None else max_disp
        iters = self.valid_iters if iters is None else iters
        if max_disp // 4 != self.max_disp // 4:
            raise ValueError(
                f"LiteAnyStereoH was built for max_disp={self.max_disp}; got max_disp={max_disp}. "
                "The Fasternet cost aggregation channel count is fixed at construction time."
            )

        left = self.normalize_image(left)
        right = self.normalize_image(right)

        stem_2x = self.stem_2(left)
        features_left = self.fnet(left)
        features_right = self.fnet(right)

        gwc_volume = build_gwc_volume_fast(
            features_left[0], features_right[0], max_disp // 4, self.cv_group
        )
        cost_volume = gwc_volume.mean(dim=1)
        cv = self.cost_agg(cost_volume, features_left)

        prob = F.softmax(cv, dim=1)
        init_disp = disparity_regression(prob, max_disp // 4)
        disp = init_disp

        net_list, inp_list, att = self._prepare_context(features_left)
        geo_fn = CombinedGeoEncodingVolume(
            features_left[0], features_right[0], gwc_volume, num_levels=self.corr_levels
        )

        batch, _, height, width = features_left[0].shape
        coords = torch.arange(width, dtype=disp.dtype, device=disp.device).reshape(
            1, 1, width, 1
        )
        coords = coords.repeat(batch, height, 1, 1)

        disp_predictions = []
        disp_up = None

        for step in range(iters):
            disp = disp.detach()
            geo_feat = geo_fn(disp, coords, self.dx)
            net_list, mask_feat_4, delta_disp = self.update_block(
                net_list, inp_list, geo_feat, disp, att
            )
            disp = disp + delta_disp
            if not test_mode or step == iters - 1:
                disp_up = self.upsample_disp(disp, mask_feat_4, stem_2x)
                if not test_mode:
                    disp_predictions.append(disp_up)

        if test_mode:
            return disp_up

        init_disp_up = (
            F.interpolate(
                init_disp, left.shape[2:], mode="bilinear", align_corners=False
            )
            * 4.0
        )
        if not disp_predictions:
            zero_mask_feat = disp.new_zeros(batch, self.mask_dim, height, width)
            disp_predictions.append(self.upsample_disp(disp, zero_mask_feat, stem_2x))

        disp_preds = list(reversed(disp_predictions))
        disp_preds.append(init_disp_up)
        if kd_mode:
            return disp_preds, features_left, features_right
        return disp_preds


# ---------------------------------------------------------------------------
# Library wrapper
# ---------------------------------------------------------------------------


class LiteAnyStereoModel(BaseStereoModel):
    """Lite Any Stereo V2 with the library's ``(left, right)`` interface."""

    config_class = LiteAnyStereoConfig

    def __init__(self, config: LiteAnyStereoConfig):
        super().__init__(config)
        if config.variant == "h":
            self.net = LiteAnyStereoH(max_disp=config.max_disparity)
        else:
            self.net = LiteAnyStereoV2(model_size=config.variant)

    def forward(
        self, left: torch.Tensor, right: torch.Tensor
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        """Return ``(B, H, W)`` disparity, or in training mode a list of them
        ordered from the first estimate to the final one."""
        mean = left.new_tensor(self.config.mean).view(1, 3, 1, 1)
        std = left.new_tensor(self.config.std).view(1, 3, 1, 1)
        height, width = left.shape[-2:]
        pad_h, pad_w = -height % 32, -width % 32
        padding = [pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2]
        left_255, right_255 = (
            F.pad((image * std + mean) * 255.0, padding, mode="replicate")
            for image in (left, right)
        )

        def _crop(disparity: torch.Tensor) -> torch.Tensor:
            top, side = padding[2], padding[0]
            return disparity[:, 0, top : top + height, side : side + width]

        output = self.net(
            left_255,
            right_255,
            max_disp=self.config.max_disparity,
            test_mode=not self.training,
        )
        if self.training:
            # The network lists the final estimate first.
            return [_crop(d) for d in reversed(output)]
        return _crop(output)

    def _backbone_module(self) -> nn.Module:
        return self.net.fnet

    @classmethod
    def _load_pretrained_weights(
        cls, model_id: str, device: str = "cpu", **kwargs
    ) -> "LiteAnyStereoModel":
        trust_checkpoint = kwargs.pop("trust_checkpoint", False)
        if model_id in _LAS_VARIANT_MAP:
            config = LiteAnyStereoConfig.from_variant(model_id)
            path = hf_hub_download(config.hub_repo_id, config.checkpoint_filename)
        else:
            config = LiteAnyStereoConfig(variant=kwargs.pop("variant", "m"))
            path = model_id
        model = cls(config)
        state = load_checkpoint(path, "cpu", trust_checkpoint)
        for key in ("model", "state_dict"):
            if key in state:
                state = state[key]
        load_weights(
            model, {"net." + k.removeprefix("module."): v for k, v in state.items()}
        )
        return model
