"""Disparity losses for stereo fine-tuning.

Disparity is in pixels and needs no scale alignment, so these are masked L1 /
smooth-L1 errors over valid ground truth. Predictions of lower resolution than
the target (AANet's multi-scale outputs) are upsampled and rescaled with the
image width.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def _match_target(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return ``pred`` shaped like ``target``, resizing disparity if needed."""
    pred = pred.float()
    if pred.shape[-2:] != target.shape[-2:]:
        low = pred.reshape(-1, 1, *pred.shape[-2:])
        low = F.interpolate(
            low, size=target.shape[-2:], mode="bilinear", align_corners=False
        )
        pred = low * (target.shape[-1] / pred.shape[-1])
    return pred.reshape(target.shape)


class DisparityLoss(nn.Module):
    """Masked disparity loss for a single prediction.

    Args:
        kind: ``"smooth_l1"`` (default) or ``"l1"``.
        beta: Smooth-L1 transition point in pixels.
        max_disparity: Ignore ground truth above this value.
    """

    def __init__(
        self,
        kind: str = "smooth_l1",
        beta: float = 1.0,
        max_disparity: Optional[float] = None,
    ) -> None:
        super().__init__()
        if kind not in ("smooth_l1", "l1"):
            raise ValueError(f"kind must be 'smooth_l1' or 'l1', got {kind!r}")
        self.kind = kind
        self.beta = beta
        self.max_disparity = max_disparity

    def _error(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        target = target.float()
        pred = _match_target(pred, target)
        mask = torch.isfinite(target)
        if valid_mask is not None:
            mask = mask & valid_mask.reshape(target.shape).bool()
        if self.max_disparity is not None:
            mask = mask & (target <= self.max_disparity)
        if not mask.any():
            return pred.sum() * 0.0
        if self.kind == "l1":
            return (pred[mask] - target[mask]).abs().mean()
        return F.smooth_l1_loss(pred[mask], target[mask], beta=self.beta)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Return ``{"loss": ..., "disparity_loss": ...}``."""
        loss = self._error(pred, target, valid_mask)
        return {"loss": loss, "disparity_loss": loss}


class SmoothL1StereoLoss(DisparityLoss):
    """:class:`DisparityLoss` fixed to smooth-L1."""

    def __init__(
        self, beta: float = 1.0, max_disparity: Optional[float] = None
    ) -> None:
        super().__init__(kind="smooth_l1", beta=beta, max_disparity=max_disparity)


class SequenceLoss(DisparityLoss):
    """Weighted sum of losses over a sequence of predictions (RAFT-Stereo style).

    In training mode every model returns a list of disparities, coarsest or
    earliest first. Prediction ``i`` of ``n`` is weighted ``gamma ** (n - 1 - i)``,
    and the weights are normalised so the loss does not grow with ``n``.

    Args:
        gamma: Decay for earlier predictions, in ``(0, 1]``.
        kind: ``"l1"`` (default) or ``"smooth_l1"``.
    """

    def __init__(
        self,
        gamma: float = 0.9,
        kind: str = "l1",
        beta: float = 1.0,
        max_disparity: Optional[float] = None,
    ) -> None:
        super().__init__(kind=kind, beta=beta, max_disparity=max_disparity)
        if not 0.0 < gamma <= 1.0:
            raise ValueError(f"gamma must be in (0, 1], got {gamma}")
        self.gamma = gamma

    def forward(
        self,
        pred: Union[torch.Tensor, Sequence[torch.Tensor]],
        target: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        preds = [pred] if isinstance(pred, torch.Tensor) else list(pred)
        if not preds:
            raise ValueError("SequenceLoss needs at least one prediction.")
        weights = [self.gamma ** (len(preds) - 1 - i) for i in range(len(preds))]
        errors = [self._error(p, target, valid_mask) for p in preds]
        loss = sum((w * e for w, e in zip(weights, errors)), errors[-1] * 0.0) / sum(
            weights
        )
        return {"loss": loss, "disparity_loss": errors[-1]}
