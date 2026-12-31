"""Show one disparity map, or several side by side."""

from __future__ import annotations

from typing import List, Optional, Union

import matplotlib.pyplot as plt
import numpy as np

from ..output import StereoOutput
from ..processing_utils import StereoProcessor

Disparity = Union[StereoOutput, np.ndarray]


def _disparity(value: Disparity) -> np.ndarray:
    if isinstance(value, StereoOutput):
        return value.disparity
    if isinstance(value, np.ndarray):
        return value
    raise TypeError(f"Expected StereoOutput or np.ndarray, got {type(value)}")


def _finish(figure, save: Optional[str]) -> None:
    figure.tight_layout()
    if save:
        figure.savefig(save, bbox_inches="tight", dpi=150)
    else:
        plt.show()
    plt.close(figure)


def show_disparity(
    result: Disparity,
    colormap: str = "turbo",
    title: Optional[str] = None,
    save: Optional[str] = None,
) -> None:
    """Display a disparity map, or save the figure to ``save``."""
    compare_disparities(
        [result], [title] if title else None, colormap=colormap, save=save
    )


def compare_disparities(
    results: List[Disparity],
    labels: Optional[List[str]] = None,
    colormap: str = "turbo",
    save: Optional[str] = None,
) -> None:
    """Display several disparity maps side by side on a shared colour scale."""
    if not results:
        raise ValueError("results must be a non-empty list.")
    if labels is not None and len(labels) != len(results):
        raise ValueError(
            f"len(labels)={len(labels)} must match len(results)={len(results)}"
        )

    maps = [_disparity(r) for r in results]
    # One scale for all panels, so colours mean the same disparity in each.
    scale = max(
        float(np.percentile(np.concatenate([m.ravel() for m in maps]), 95)), 1.0
    )
    figure, axes = plt.subplots(1, len(maps), figsize=(6 * len(maps), 5), squeeze=False)
    for index, (disparity, axis) in enumerate(zip(maps, axes[0])):
        clipped = np.clip(disparity, 0, scale)
        axis.imshow(StereoProcessor._colorize(clipped, colormap))
        axis.axis("off")
        if labels:
            axis.set_title(labels[index])
    _finish(figure, save)
