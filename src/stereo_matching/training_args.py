"""StereoTrainingArguments — hyperparameters for a fine-tuning run."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

_SCHEDULERS = ("cosine", "linear", "step", "plateau", "onecycle")
_METRICS = ("epe", "bad1", "bad2", "bad3", "d1")
_LOSSES = ("l1", "smooth_l1")


@dataclass
class StereoTrainingArguments:
    """All hyperparameters for a stereo training run.

    Args:
        output_dir: Directory for checkpoints. Created if missing.
        num_epochs: Total training epochs.
        learning_rate: Base learning rate.
        backbone_lr_scale: Backbone learning rate relative to ``learning_rate``.
        weight_decay: AdamW weight decay.
        batch_size: Pairs per step.
        gradient_clip_val: Maximum gradient norm; 0 disables clipping.
        freeze_backbone_epochs: Keep the backbone frozen for this many epochs.
        freeze_bn: Keep batch-norm layers in eval mode, which is usual when
            fine-tuning with small batches.
        lr_scheduler: ``"cosine"``, ``"linear"``, ``"step"``, ``"plateau"`` or
            ``"onecycle"`` (stepped every batch).
        warmup_epochs: Linear warmup epochs (cosine, linear and step only).
        loss: ``"l1"`` or ``"smooth_l1"``.
        sequence_gamma: Weight decay over the model's intermediate predictions.
        max_disparity: Ignore ground truth above this; None keeps everything.
        eval_metric: ``"epe"``, ``"bad1"``, ``"bad2"``, ``"bad3"`` or ``"d1"``.
        save_every_n_epochs: Checkpoint interval.
        eval_every_n_epochs: Validation interval.
        log_every_n_steps: Logging interval.
        mixed_precision: CUDA automatic mixed precision.
        dataloader_num_workers: DataLoader workers.
        seed: Random seed.
    """

    output_dir: str

    num_epochs: int = 25
    learning_rate: float = 2e-5
    backbone_lr_scale: float = 0.1
    weight_decay: float = 1e-5
    batch_size: int = 4
    gradient_clip_val: float = 1.0

    freeze_backbone_epochs: int = 0
    freeze_bn: bool = True

    lr_scheduler: str = "cosine"
    warmup_epochs: int = 0

    loss: str = "l1"
    sequence_gamma: float = 0.9
    max_disparity: float | None = None

    eval_metric: str = "epe"
    save_every_n_epochs: int = 5
    eval_every_n_epochs: int = 1
    log_every_n_steps: int = 50

    mixed_precision: bool = False
    dataloader_num_workers: int = 4
    seed: int = 42

    def __post_init__(self) -> None:
        for name, allowed in (
            ("lr_scheduler", _SCHEDULERS),
            ("eval_metric", _METRICS),
            ("loss", _LOSSES),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(
                    f"{name} must be one of {allowed}, got {getattr(self, name)!r}"
                )
        for name in (
            "num_epochs",
            "batch_size",
            "save_every_n_epochs",
            "eval_every_n_epochs",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")

    def to_json(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(dataclasses.asdict(self), indent=2))

    @classmethod
    def from_json(cls, path: str) -> "StereoTrainingArguments":
        data = json.loads(Path(path).read_text())
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})
