"""evaluate() and compare()."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Union, cast

import torch
from tqdm import tqdm

from ..output import StereoOutput
from .metrics import STEREO_METRICS, StereoEvaluator

logger = logging.getLogger(__name__)


def _load_dataset(dataset, split: str, dataset_root: Optional[str], kwargs: dict):
    if not isinstance(dataset, str):
        return dataset
    from ..data import load_dataset

    return load_dataset(dataset, split=split, root=dataset_root, **kwargs)


def evaluate(
    model: Union[str, torch.nn.Module],
    dataset,
    split: str = "train",
    dataset_root: Optional[str] = None,
    device: Optional[str] = None,
    num_samples: Optional[int] = None,
    **dataset_kwargs: Any,
) -> Dict[str, float]:
    """Disparity metrics for a model on a stereo dataset.

    Each pair goes through the same preprocessing and postprocessing as
    :func:`~stereo_matching.pipeline`, and is scored at the dataset's native
    resolution.

    Args:
        model: Variant ID or a loaded model.
        dataset: Dataset name (see :func:`stereo_matching.data.load_dataset`) or
            a :class:`~stereo_matching.data.BaseStereoDataset`. Its transform is
            not applied.
        split: Dataset split.
        dataset_root: Dataset directory, when ``dataset`` is a name.
        device: Device string; defaults to the loaded model's, or auto-detect.
        num_samples: Evaluate only the first N pairs.

    Returns:
        ``epe``, ``bad1``, ``bad2``, ``bad3``, ``d1`` (fractions in ``[0, 1]``),
        ``n_pixels`` and ``n_samples``.
    """
    from ..models.auto import AutoStereoModel
    from ..processing_utils import StereoProcessor

    data = _load_dataset(dataset, split, dataset_root, dataset_kwargs)
    module: Any
    if isinstance(model, str):
        module = AutoStereoModel.from_pretrained(model, device=device)
    else:
        module = model if device is None else model.to(device)
    module.eval()
    parameter = next(module.parameters())
    processor = StereoProcessor(module.config)

    n = len(data) if num_samples is None else min(num_samples, len(data))
    evaluator = StereoEvaluator()
    for index in tqdm(range(n), desc="Evaluating", unit="pair"):
        left, right, disparity, valid = data._masked_sample(index)
        inputs = processor(left, right)
        with torch.no_grad():
            raw = module(
                inputs["left_values"].to(parameter.device, parameter.dtype),
                inputs["right_values"].to(parameter.device, parameter.dtype),
            )
        pred = cast(
            StereoOutput,
            processor.postprocess(raw, inputs["original_sizes"], colorize=False),
        )
        evaluator.update(
            torch.from_numpy(pred.disparity),
            torch.from_numpy(disparity.copy()),
            torch.from_numpy(valid.copy()),
        )

    results = evaluator.compute()
    results["n_samples"] = n
    return results


def compare(
    models: List[Union[str, torch.nn.Module]],
    dataset,
    split: str = "train",
    dataset_root: Optional[str] = None,
    device: Optional[str] = None,
    num_samples: Optional[int] = None,
    print_table: bool = True,
    **dataset_kwargs: Any,
) -> Dict[str, Dict[str, float]]:
    """Run :func:`evaluate` for several models on one dataset.

    A model that fails is reported with NaN metrics so the others still run.
    """
    data = _load_dataset(dataset, split, dataset_root, dataset_kwargs)
    results: Dict[str, Dict[str, float]] = {}
    for index, model in enumerate(models):
        name = model if isinstance(model, str) else f"{type(model).__name__}-{index}"
        try:
            results[name] = evaluate(
                model, data, device=device, num_samples=num_samples
            )
        except Exception as exc:
            logger.error("Failed to evaluate %s: %s", name, exc)
            results[name] = {
                **{key: float("nan") for key in STEREO_METRICS},
                "n_samples": 0,
            }
    if print_table:
        _print_table(results)
    return results


def _print_table(results: Dict[str, Dict[str, float]]) -> None:
    width = max((len(name) for name in results), default=5) + 2
    header = f"{'Model':<{width}}" + "".join(f"{key:>10}" for key in STEREO_METRICS)
    print(header)
    print("-" * len(header))
    for name, metrics in results.items():
        row = "".join(f"{metrics[key]:>10.4f}" for key in STEREO_METRICS)
        print(f"{name:<{width}}{row}  n={metrics['n_samples']}")
    print("Lower is better.")
