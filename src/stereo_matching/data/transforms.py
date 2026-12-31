"""Composition of paired stereo transforms."""

from __future__ import annotations

from typing import List, Tuple

import torch


class Compose:
    """Chain multiple paired transforms together.

    Args:
        transforms: Sequence of callables, each accepting and returning
            ``(pixel_values, disparity, valid_mask)``.
    """

    def __init__(self, transforms: List):
        self.transforms = transforms

    def __call__(
        self,
        pixel_values: torch.Tensor,
        disparity: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        for t in self.transforms:
            pixel_values, disparity, valid_mask = t(pixel_values, disparity, valid_mask)
        return pixel_values, disparity, valid_mask

    def __repr__(self) -> str:
        lines = [self.__class__.__name__ + "("]
        for t in self.transforms:
            lines.append(f"    {t},")
        lines.append(")")
        return "\n".join(lines)
