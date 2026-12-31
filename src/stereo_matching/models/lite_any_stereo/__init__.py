"""
Lite Any Stereo V2 model package.

Importing this package self-registers the model family in MODEL_REGISTRY.
The modeling class is loaded lazily on first use (defers torch import).
"""

from ...registry import MODEL_REGISTRY
from .configuration_lite_any_stereo import _LAS_VARIANT_MAP, LiteAnyStereoConfig


def _load_model_cls():
    from .modeling_lite_any_stereo import LiteAnyStereoModel

    return LiteAnyStereoModel


MODEL_REGISTRY.register(
    model_type="lite-any-stereo",
    config_cls=LiteAnyStereoConfig,
    model_cls=_load_model_cls,
    variant_ids=list(_LAS_VARIANT_MAP),
)


def __getattr__(name):
    if name == "LiteAnyStereoModel":
        return _load_model_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["LiteAnyStereoConfig", "LiteAnyStereoModel"]
