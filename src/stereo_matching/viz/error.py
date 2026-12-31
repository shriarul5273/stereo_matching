"""Per-pixel disparity error heatmap."""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from .display import Disparity, _disparity, _finish


def plot_error_map(
    prediction: Disparity,
    ground_truth: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    max_error: float = 3.0,
    save: Optional[str] = None,
) -> None:
    """Plot ``|prediction - ground_truth|`` in pixels.

    Args:
        prediction: StereoOutput or ``(H, W)`` disparity.
        ground_truth: ``(H, W)`` disparity.
        valid_mask: Pixels to show. Defaults to finite, positive ground truth.
        max_error: Errors at or above this saturate the colour scale.
        save: Write the figure here instead of showing it.
    """
    predicted = _disparity(prediction)
    if predicted.shape != ground_truth.shape:
        raise ValueError(f"Shapes differ: {predicted.shape} vs {ground_truth.shape}")
    if valid_mask is None:
        valid_mask = np.isfinite(ground_truth) & (ground_truth > 0)

    error = np.full(predicted.shape, np.nan, dtype=np.float32)
    error[valid_mask] = np.abs(predicted[valid_mask] - ground_truth[valid_mask])

    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(error, cmap="hot", vmin=0.0, vmax=max_error)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="px")
    mean = float(np.nanmean(error)) if valid_mask.any() else float("nan")
    axis.set_title(f"Disparity error (mean {mean:.2f} px)")
    axis.axis("off")
    _finish(figure, save)
