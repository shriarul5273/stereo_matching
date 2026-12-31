import pytest

from stereo_matching import compute_sparsity, make_pruning_permanent, prune_model


def test_prune_and_report(tiny_model):
    prune_model(tiny_model, amount=0.5)
    assert compute_sparsity(tiny_model)["overall"] == pytest.approx(0.5, abs=0.01)


def test_deferred_permanence(tiny_model):
    prune_model(tiny_model, amount=0.5, make_permanent=False, exclude=["head"])
    assert hasattr(tiny_model.backbone[0], "weight_mask")
    make_pruning_permanent(tiny_model)
    assert not hasattr(tiny_model.backbone[0], "weight_mask")
    assert compute_sparsity(tiny_model)["head"] == 0


def test_invalid_amount(tiny_model):
    with pytest.raises(ValueError):
        prune_model(tiny_model, amount=1.0)
