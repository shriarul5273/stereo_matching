"""LiteAnyStereoConfig — configuration for Lite Any Stereo V2."""

from __future__ import annotations

from typing import Any

from ...configuration_utils import BaseStereoConfig

_LAS_VARIANT_MAP = {
    "lite-any-stereo": "m",
    "lite-any-stereo-s": "s",
    "lite-any-stereo-m": "m",
    "lite-any-stereo-l": "l",
    "lite-any-stereo-h": "h",
}


class LiteAnyStereoConfig(BaseStereoConfig):
    """``variant`` is the model size: ``"s"``, ``"m"``, ``"l"`` or ``"h"``."""

    model_type = "lite-any-stereo"

    def __init__(self, variant: str = "m", **kwargs: Any):
        if variant not in ("s", "m", "l", "h"):
            raise ValueError(f"variant must be 's', 'm', 'l' or 'h', got {variant!r}")
        super().__init__(**kwargs)
        self.variant = variant

    @classmethod
    def from_variant(cls, variant_id: str) -> "LiteAnyStereoConfig":
        if variant_id not in _LAS_VARIANT_MAP:
            raise ValueError(
                f"Unknown variant '{variant_id}'. Available: {list(_LAS_VARIANT_MAP)}"
            )
        return cls(variant=_LAS_VARIANT_MAP[variant_id])

    @property
    def hub_repo_id(self) -> str:
        return "tomtomtommi/LiteAnyStereoV2"

    @property
    def checkpoint_filename(self) -> str:
        return f"LAS2_{self.variant.upper()}.pth"
