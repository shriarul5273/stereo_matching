"""StereoTrainer — fine-tuning loop for stereo matching models."""

from __future__ import annotations

import dataclasses
import json
import logging
import random
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .evaluation.metrics import StereoEvaluator
from .loading import load_checkpoint, load_weights
from .losses import SequenceLoss
from .modeling_utils import BaseStereoModel
from .training_args import StereoTrainingArguments

logger = logging.getLogger(__name__)


class StereoTrainer:
    """Train or fine-tune a stereo model on disparity ground truth.

    Args:
        model: A :class:`~stereo_matching.modeling_utils.BaseStereoModel`, loaded
            with ``for_training=True``.
        args: :class:`~stereo_matching.training_args.StereoTrainingArguments`.
        train_dataset: Yields ``{"pixel_values", "disparity", "valid_mask"}``
            with ``pixel_values`` of shape ``(6, H, W)``, normalised with the
            model's mean and std (see :mod:`stereo_matching.data`).
        eval_dataset: Optional validation dataset in the same format.

    Example::

        trainer = StereoTrainer(model, args, train_dataset, eval_dataset)
        trainer.train()
    """

    def __init__(
        self,
        model: BaseStereoModel,
        args: StereoTrainingArguments,
        train_dataset,
        eval_dataset=None,
    ) -> None:
        self.model = model
        self.args = args
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset

        parameter = next(model.parameters(), None)
        if parameter is None:
            raise RuntimeError("Model has no parameters.")
        self.device = parameter.device

        self.loss_fn = SequenceLoss(
            gamma=args.sequence_gamma, kind=args.loss, max_disparity=args.max_disparity
        )
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.scheduler: Any = None
        self.best_metric = float("inf")
        self.global_step = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self, resume_from: Optional[str] = None) -> None:
        """Run the training loop, optionally resuming from a checkpoint directory."""
        self._seed()
        train_loader = self._loader(self.train_dataset, shuffle=True)
        if len(train_loader) == 0:
            raise ValueError(
                f"train_dataset has {len(self.train_dataset)} samples, fewer than "
                f"batch_size={self.args.batch_size}."
            )
        eval_loader = (
            self._loader(self.eval_dataset, shuffle=False)
            if self.eval_dataset is not None
            else None
        )

        # Freeze before building the optimiser so frozen parameters can be
        # added back as their own group when the backbone is unfrozen.
        self._build_optimizer()
        self._build_scheduler(len(train_loader))
        start_epoch = self.load_checkpoint(resume_from) if resume_from else 0
        if start_epoch < self.args.freeze_backbone_epochs:
            self.model.freeze_backbone()

        scaler = (
            torch.amp.GradScaler("cuda")
            if self.args.mixed_precision and self.device.type == "cuda"
            else None
        )

        for epoch in range(start_epoch, self.args.num_epochs):
            if epoch == self.args.freeze_backbone_epochs and epoch > 0:
                self.model.unfreeze_backbone()

            logger.info(
                "Epoch %d train: %s",
                epoch,
                self._train_epoch(epoch, train_loader, scaler),
            )

            metrics = None
            if (
                eval_loader is not None
                and (epoch + 1) % self.args.eval_every_n_epochs == 0
            ):
                metrics = self.evaluate(eval_loader)
                logger.info("Epoch %d eval: %s", epoch, metrics)

            if self.scheduler is not None:
                if self.args.lr_scheduler == "plateau":
                    if metrics is not None:
                        self.scheduler.step(metrics[self.args.eval_metric])
                elif self.args.lr_scheduler != "onecycle":
                    self.scheduler.step()

            if (
                metrics is not None
                and metrics[self.args.eval_metric] < self.best_metric
            ):
                self.best_metric = metrics[self.args.eval_metric]
                self._save(epoch, "best_model")
            if (epoch + 1) % self.args.save_every_n_epochs == 0:
                self._save(epoch, f"checkpoint_epoch_{epoch:04d}")

        self._save(self.args.num_epochs - 1, "final")

    def evaluate(self, loader: Optional[DataLoader] = None) -> dict:
        """Disparity metrics on the validation set at its dataset resolution."""
        if loader is None:
            if self.eval_dataset is None:
                raise ValueError("No eval_dataset was given.")
            loader = self._loader(self.eval_dataset, shuffle=False)
        was_training = self.model.training
        self.model.eval()
        evaluator = StereoEvaluator()
        with torch.no_grad():
            for batch in loader:
                left, right = self._views(batch)
                pred = self.model(left, right)
                evaluator.update(
                    pred.cpu(), batch["disparity"].squeeze(1), batch["valid_mask"]
                )
        self.model.train(was_training)
        return evaluator.compute()

    def load_checkpoint(self, checkpoint_dir: str) -> int:
        """Restore weights and training state; returns the next epoch."""
        directory = Path(checkpoint_dir)
        model_path = directory / "model.pt"
        if not model_path.exists():
            raise FileNotFoundError(f"No model.pt found in {directory}")
        load_weights(self.model, load_checkpoint(model_path, map_location=self.device))

        state_path = directory / "training_state.pt"
        if not state_path.exists():
            return 0
        state = load_checkpoint(state_path)
        if self.optimizer is not None:
            self.optimizer.load_state_dict(state["optimizer"])
        if self.scheduler is not None and state.get("scheduler") is not None:
            self.scheduler.load_state_dict(state["scheduler"])
        self.best_metric = state.get("best_metric", self.best_metric)
        self.global_step = state.get("global_step", 0)
        return state["epoch"] + 1

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _seed(self) -> None:
        random.seed(self.args.seed)
        np.random.seed(self.args.seed)
        torch.manual_seed(self.args.seed)

    def _loader(self, dataset, shuffle: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.args.batch_size if shuffle else 1,
            shuffle=shuffle,
            drop_last=shuffle,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.device.type == "cuda",
        )

    def _views(self, batch: dict) -> tuple:
        pixels = batch["pixel_values"].to(self.device, non_blocking=True)
        return pixels[:, :3], pixels[:, 3:]

    def _build_optimizer(self) -> None:
        backbone = self.model._backbone_module()
        backbone_ids = (
            {id(p) for p in backbone.parameters()} if backbone is not None else set()
        )
        groups = []
        for in_backbone, scale in ((False, 1.0), (True, self.args.backbone_lr_scale)):
            params = [
                p
                for p in self.model.parameters()
                if (id(p) in backbone_ids) == in_backbone and p.requires_grad
            ]
            if params:
                groups.append({"params": params, "lr": self.args.learning_rate * scale})
        if not groups:
            raise RuntimeError("No trainable parameters.")
        self.optimizer = torch.optim.AdamW(groups, weight_decay=self.args.weight_decay)

    def _build_scheduler(self, steps_per_epoch: int) -> None:
        assert self.optimizer is not None
        args = self.args
        sched = torch.optim.lr_scheduler
        main: Any
        if args.lr_scheduler == "plateau":
            self.scheduler = sched.ReduceLROnPlateau(
                self.optimizer, factor=0.5, patience=3
            )
            return
        if args.lr_scheduler == "onecycle":
            self.scheduler = sched.OneCycleLR(
                self.optimizer,
                max_lr=[g["lr"] for g in self.optimizer.param_groups],
                total_steps=args.num_epochs * steps_per_epoch,
            )
            return
        epochs = max(1, args.num_epochs - args.warmup_epochs)
        if args.lr_scheduler == "cosine":
            main = sched.CosineAnnealingLR(self.optimizer, T_max=epochs, eta_min=1e-7)
        elif args.lr_scheduler == "linear":
            main = sched.LinearLR(self.optimizer, 1.0, 0.01, total_iters=epochs)
        else:
            main = sched.StepLR(self.optimizer, step_size=10, gamma=0.5)
        if args.warmup_epochs > 0:
            warmup = sched.LinearLR(
                self.optimizer, 0.01, 1.0, total_iters=args.warmup_epochs
            )
            self.scheduler = sched.SequentialLR(
                self.optimizer, [warmup, main], milestones=[args.warmup_epochs]
            )
        else:
            self.scheduler = main

    def _train_epoch(self, epoch: int, loader: DataLoader, scaler) -> dict:
        assert self.optimizer is not None
        self.model.train()
        if self.args.freeze_bn:
            for module in self.model.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()

        totals: dict = {}
        steps = 0
        bar = tqdm(loader, desc=f"Train {epoch}", unit="batch", leave=False)
        for batch in bar:
            left, right = self._views(batch)
            target = batch["disparity"].to(self.device).squeeze(1)
            valid = batch["valid_mask"].to(self.device).squeeze(1)

            self.optimizer.zero_grad()
            with torch.autocast(self.device.type, enabled=scaler is not None):
                losses = self.loss_fn(self.model(left, right), target, valid)

            if scaler is not None:
                scaler.scale(losses["loss"]).backward()
                scaler.unscale_(self.optimizer)
            else:
                losses["loss"].backward()
            if self.args.gradient_clip_val > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.args.gradient_clip_val
                )
            if scaler is not None:
                scaler.step(self.optimizer)
                scaler.update()
            else:
                self.optimizer.step()
            if self.args.lr_scheduler == "onecycle" and self.scheduler is not None:
                self.scheduler.step()

            for key, value in losses.items():
                totals[key] = totals.get(key, 0.0) + value.item()
            steps += 1
            self.global_step += 1
            bar.set_postfix(loss=f"{totals['loss'] / steps:.4f}")
            if self.global_step % self.args.log_every_n_steps == 0:
                logger.info(
                    "Step %d: loss=%.4f", self.global_step, totals["loss"] / steps
                )

        return {key: value / max(1, steps) for key, value in totals.items()}

    def _save(self, epoch: int, name: str) -> None:
        directory = Path(self.args.output_dir) / name
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), directory / "model.pt")
        torch.save(
            {
                "epoch": epoch,
                "global_step": self.global_step,
                "best_metric": self.best_metric,
                "args": dataclasses.asdict(self.args),
                "optimizer": self.optimizer.state_dict() if self.optimizer else None,
                "scheduler": self.scheduler.state_dict() if self.scheduler else None,
            },
            directory / "training_state.pt",
        )
        config = getattr(self.model, "config", None)
        if config is not None:
            (directory / "config.json").write_text(
                json.dumps(config.to_dict(), indent=2)
            )
