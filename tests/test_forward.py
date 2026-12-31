"""Offline forward and backward passes of every family with random weights."""

import pytest
import torch

from stereo_matching import MODEL_REGISTRY
from stereo_matching.losses import SequenceLoss

HEIGHT, WIDTH = 96, 192
# Building FoundationStereo fetches DINOv2 code and weights through torch.hub.
SLOW = {"foundation-stereo"}


@pytest.fixture(autouse=True)
def no_pretrained_backbones(monkeypatch):
    """Some families ask timm for ImageNet weights, which a test must not download."""
    timm = pytest.importorskip("timm")
    create = timm.create_model
    monkeypatch.setattr(
        timm,
        "create_model",
        lambda *args, **kwargs: create(*args, **{**kwargs, "pretrained": False}),
    )


def _families():
    return [
        pytest.param(name, marks=pytest.mark.slow) if name in SLOW else name
        for name in MODEL_REGISTRY.list_model_types()
    ]


@pytest.mark.parametrize("model_type", _families())
def test_forward_and_backward(model_type):
    torch.manual_seed(0)
    config = MODEL_REGISTRY.get_config_cls(model_type)()
    config.num_iters = 2
    model = MODEL_REGISTRY.get_model_cls(model_type)(config)
    left = torch.randn(1, 3, HEIGHT, WIDTH)
    right = torch.randn(1, 3, HEIGHT, WIDTH)

    model.eval()
    with torch.no_grad():
        output = model(left, right)
    assert output.shape == (1, HEIGHT, WIDTH)
    assert torch.isfinite(output).all()

    assert model._backbone_module() is not None

    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()
    predictions = model(left, right)
    assert isinstance(predictions, list) and predictions
    loss = SequenceLoss()(predictions, torch.rand(1, HEIGHT, WIDTH) * 20)["loss"]
    loss.backward()
    assert torch.isfinite(loss)
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()
    )
