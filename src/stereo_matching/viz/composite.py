"""Images composed from a stereo pair and its disparity."""

from __future__ import annotations

import cv2
import numpy as np

from ..processing_utils import StereoProcessor
from .display import Disparity, _disparity


def overlay_disparity(
    image: np.ndarray,
    result: Disparity,
    alpha: float = 0.5,
    colormap: str = "turbo",
) -> np.ndarray:
    """Blend colourised disparity over the left RGB image."""
    colored = StereoProcessor._colorize(_disparity(result), colormap)
    return cv2.addWeighted(image, 1.0 - alpha, colored, alpha, 0)


def create_anaglyph(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Red-cyan anaglyph of a rectified RGB pair (left eye red)."""
    if left.shape != right.shape:
        raise ValueError(f"Views differ in size: {left.shape} vs {right.shape}")
    anaglyph = right.copy()
    anaglyph[:, :, 0] = left[:, :, 0]
    return anaglyph
