"""
stereo_matching — A Transformers-style Python library for stereo depth estimation.

Provides a unified, modular API for running, comparing, and integrating
stereo matching models.
"""

from .output import StereoOutput
from .configuration_utils import BaseStereoConfig
from .registry import MODEL_REGISTRY

# Auto classes
from .models.auto import AutoStereoModel, AutoProcessor

# Ensure model modules are imported so they self-register.
# These are torch-free — modeling classes are loaded lazily on first use.
from .models import raft_stereo
from .models import crestereo
from .models import aanet
from .models import foundation_stereo
from .models import igev_stereo
from .models import igev_plusplus
from .models import s2m2
from .models import unimatch
from .models import lite_any_stereo


def load_dataset(
    name, split="train", root=None, download=True, transform=None, **kwargs
):
    """Load a stereo dataset by name. See :mod:`stereo_matching.data` for details."""
    from .data import load_dataset as _load

    return _load(
        name, split=split, root=root, download=download, transform=transform, **kwargs
    )


_LAZY = {
    "StereoTrainer": "trainer",
    "StereoTrainingArguments": "training_args",
    "SequenceLoss": "losses",
    "SmoothL1StereoLoss": "losses",
    "DisparityLoss": "losses",
    "get_stereo_train_transforms": "data",
    "get_stereo_val_transforms": "data",
    "evaluate": "evaluation",
    "compare": "evaluation",
    "profile_latency": "evaluation",
    "StereoEvaluator": "evaluation",
    "VideoStream": "video",
    "StereoVideoStream": "video",
    "process_video": "video",
    "prune_model": "pruning",
    "compute_sparsity": "pruning",
    "make_pruning_permanent": "pruning",
    "export_onnx": "export",
    "quantize_model": "quantization",
    "quantize_onnx": "quantization",
}


def __getattr__(name):
    """Defer torch-heavy imports until first use."""
    if name == "BaseStereoModel":
        from .modeling_utils import BaseStereoModel

        globals()["BaseStereoModel"] = BaseStereoModel
        return BaseStereoModel
    if name == "StereoProcessor":
        from .processing_utils import StereoProcessor

        globals()["StereoProcessor"] = StereoProcessor
        return StereoProcessor
    if name == "StereoPipeline":
        from .pipeline_utils import StereoPipeline

        globals()["StereoPipeline"] = StereoPipeline
        return StereoPipeline
    if name == "pipeline":
        from .pipeline_utils import pipeline

        globals()["pipeline"] = pipeline
        return pipeline
    if name == "viz":
        import importlib

        value = importlib.import_module(".viz", __name__)
        globals()[name] = value
        return value
    if name in _LAZY:
        import importlib

        value = getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "StereoOutput",
    "BaseStereoConfig",
    "BaseStereoModel",
    "StereoProcessor",
    "StereoPipeline",
    "pipeline",
    "AutoStereoModel",
    "AutoProcessor",
    "MODEL_REGISTRY",
    "load_dataset",
    "viz",
    "StereoTrainer",
    "StereoTrainingArguments",
    "SequenceLoss",
    "SmoothL1StereoLoss",
    "DisparityLoss",
    "get_stereo_train_transforms",
    "get_stereo_val_transforms",
    "evaluate",
    "compare",
    "profile_latency",
    "StereoEvaluator",
    "VideoStream",
    "StereoVideoStream",
    "process_video",
    "prune_model",
    "compute_sparsity",
    "make_pruning_permanent",
    "export_onnx",
    "quantize_model",
    "quantize_onnx",
]

try:
    from importlib.metadata import PackageNotFoundError, version

    __version__ = version("stereo_matching")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"
