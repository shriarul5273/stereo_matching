from pathlib import Path

import pytest

import stereo_matching

MODELS = Path(stereo_matching.__file__).parent / "models"
FAMILIES = sorted(
    p.parent.name for p in MODELS.glob("*/modeling_*.py") if p.parent.name != "auto"
)


@pytest.mark.parametrize("family", FAMILIES)
def test_every_bundled_family_carries_its_licence(family):
    assert (MODELS / family / "LICENSE").is_file()
