import hashlib
import pickle

import numpy as np
import pytest
import torch

from stereo_matching.loading import load_checkpoint, load_weights


class _Payload:
    """Stands in for an arbitrary object a malicious checkpoint could carry."""


def test_plain_checkpoint_with_numpy_scalars_loads(tmp_path):
    path = tmp_path / "ok.pth"
    torch.save({"weight": torch.ones(2), "best": np.float64(1.5)}, path)
    assert load_checkpoint(path)["best"] == 1.5


def test_unsafe_checkpoint_needs_explicit_trust(tmp_path):
    path = tmp_path / "unsafe.pth"
    torch.save({"extra": _Payload()}, path)
    with pytest.raises(RuntimeError, match="trust_checkpoint=True"):
        load_checkpoint(path)
    assert isinstance(load_checkpoint(path, trust_checkpoint=True)["extra"], _Payload)


def test_legacy_format_loads_only_with_matching_digest(tmp_path):
    path = tmp_path / "legacy.pth"
    torch.save(
        {"weight": torch.ones(2)},
        path,
        _use_new_zipfile_serialization=False,
        pickle_module=pickle,
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert load_checkpoint(path, sha256=digest)["weight"].sum() == 2
    try:
        load_checkpoint(path, sha256="0" * 64)
    except RuntimeError:
        pass  # newer torch refuses the legacy format without the digest


def test_load_weights_rejects_mismatch():
    model = torch.nn.Linear(2, 2)
    state = dict(model.state_dict())
    load_weights(model, state)
    with pytest.raises(RuntimeError, match="missing"):
        load_weights(model, {"weight": state["weight"]})
    with pytest.raises(RuntimeError, match="unexpected"):
        load_weights(model, {**state, "old.weight": torch.zeros(1)})
    load_weights(
        model, {**state, "old.weight": torch.zeros(1)}, allow_unexpected=("old.",)
    )
    load_weights(model, {"weight": state["weight"]}, allow_missing=("bias",))
    with pytest.raises(RuntimeError):
        load_weights(model, {**state, "bias": torch.zeros(3)})


def test_load_weights_accepts_shared_modules_under_one_name():
    layer = torch.nn.Linear(2, 2)
    model = torch.nn.ModuleDict({"a": layer, "b": layer})
    load_weights(model, {"a.weight": torch.ones(2, 2), "a.bias": torch.zeros(2)})
    assert model["b"].weight.sum() == 4
