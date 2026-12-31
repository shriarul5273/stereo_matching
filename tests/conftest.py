import numpy as np
import pytest
import torch
from PIL import Image

from stereo_matching import BaseStereoConfig, BaseStereoModel


class TinyStereo(BaseStereoModel):
    """A two-layer stand-in with the same interface as the real families."""

    def __init__(self, config=None):
        super().__init__(config or BaseStereoConfig(input_size=32))
        self.backbone = torch.nn.Sequential(
            torch.nn.Conv2d(6, 4, 3, padding=1), torch.nn.BatchNorm2d(4)
        )
        self.head = torch.nn.Conv2d(4, 1, 1)

    def forward(self, left, right):
        features = self.backbone(torch.cat([left, right], dim=1))
        disparity = self.head(features).squeeze(1)
        return [disparity * 0.5, disparity] if self.training else disparity


@pytest.fixture
def tiny_model():
    torch.manual_seed(0)
    return TinyStereo()


@pytest.fixture
def stereo_dir(tmp_path):
    """A folder dataset of three pairs with constant disparity 4."""
    rng = np.random.default_rng(0)
    for name in ("left", "right", "disparity"):
        (tmp_path / name).mkdir()
    for index in range(3):
        for side in ("left", "right"):
            pixels = rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(tmp_path / side / f"{index}.png")
        np.save(
            tmp_path / "disparity" / f"{index}.npy", np.full((48, 64), 4.0, np.float32)
        )
    return tmp_path
