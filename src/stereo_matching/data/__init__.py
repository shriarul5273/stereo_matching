"""Stereo datasets and paired augmentations."""

from __future__ import annotations

from typing import Any, Optional

from .stereo import (
    BaseStereoDataset,
    KITTI2015Dataset,
    Middlebury2014Dataset,
    StereoCenterCrop,
    StereoColorJitter,
    StereoFolderDataset,
    StereoNormalize,
    StereoRandomCrop,
    StereoRandomScale,
    get_stereo_train_transforms,
    get_stereo_val_transforms,
    read_disparity,
    read_pfm,
)
from .transforms import Compose

_DATASETS = {
    "middlebury_2014": Middlebury2014Dataset,
    "kitti_2015": KITTI2015Dataset,
    "stereo_folder": StereoFolderDataset,
}
_ALIASES = {
    "middlebury": "middlebury_2014",
    "kitti": "kitti_2015",
    "folder": "stereo_folder",
}


def load_dataset(
    name: str,
    split: str = "train",
    root: Optional[str] = None,
    download: bool = True,
    transform=None,
    **kwargs: Any,
) -> BaseStereoDataset:
    """Load a stereo dataset by name.

    ``stereo_folder`` takes ``left_dir``, ``right_dir`` and ``disparity_dir``,
    or a ``root`` containing ``left/``, ``right/`` and optionally
    ``disparity/``. ``split`` and ``download`` only apply to the benchmarks.
    """
    key = _ALIASES.get(name, name)
    if key not in _DATASETS:
        raise ValueError(f"Unknown dataset {name!r}. Available: {sorted(_DATASETS)}")

    if key == "stereo_folder":
        if root is not None:
            from pathlib import Path

            base = Path(root)
            kwargs.setdefault("left_dir", base / "left")
            kwargs.setdefault("right_dir", base / "right")
            if (base / "disparity").is_dir():
                kwargs.setdefault("disparity_dir", base / "disparity")
        return StereoFolderDataset(transform=transform, **kwargs)
    if key == "kitti_2015":
        if root is None:
            raise ValueError(
                "kitti_2015 needs root= (it cannot be downloaded automatically)."
            )
        return KITTI2015Dataset(root=root, split=split, transform=transform, **kwargs)
    return Middlebury2014Dataset(
        root=root, split=split, download=download, transform=transform, **kwargs
    )


__all__ = [
    "BaseStereoDataset",
    "Compose",
    "KITTI2015Dataset",
    "Middlebury2014Dataset",
    "StereoCenterCrop",
    "StereoColorJitter",
    "StereoFolderDataset",
    "StereoNormalize",
    "StereoRandomCrop",
    "StereoRandomScale",
    "get_stereo_train_transforms",
    "get_stereo_val_transforms",
    "load_dataset",
    "read_disparity",
    "read_pfm",
]
