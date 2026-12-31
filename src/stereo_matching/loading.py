"""
Safe checkpoint loading shared by every model family.

Checkpoints are pickle files. Loading one with ``weights_only=False`` can run
arbitrary code, so that only happens when the caller passes
``trust_checkpoint=True``. Weights that do not match the network are an error
rather than a partially initialised model.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import pickle
from pathlib import Path
from typing import Any, Iterable, Sequence, Union

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def _numpy_scalar_globals() -> list:
    """Globals needed to unpickle numpy scalars, which some training checkpoints store.

    These only rebuild plain numeric values, so allowing them does not let a
    checkpoint run code.
    """
    try:
        from numpy._core.multiarray import scalar
    except ImportError:  # numpy < 2
        from numpy.core.multiarray import scalar

    dtypes = [np.float16, np.float32, np.float64, np.int32, np.int64, np.bool_]
    return [
        scalar,
        # numpy 2 pickles refer to the old module path by name.
        (scalar, "numpy.core.multiarray.scalar"),
        np.dtype,
        *{type(np.dtype(t)) for t in dtypes},
    ]


def _safe_globals() -> contextlib.AbstractContextManager:
    return torch.serialization.safe_globals(_numpy_scalar_globals())


def _file_sha256(path: Union[str, Path]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_checkpoint(
    path: Union[str, Path],
    map_location: Any = "cpu",
    trust_checkpoint: bool = False,
    sha256: str | None = None,
) -> Any:
    """``torch.load`` a checkpoint without executing arbitrary pickled code.

    Args:
        path: Checkpoint file.
        map_location: Passed to :func:`torch.load`.
        trust_checkpoint: Load with ``weights_only=False``. Only for files you
            trust: it lets the file run code.
        sha256: Digest of a known, inspected file. A file with exactly this
            content is loaded even if its format predates safe loading.

    Raises:
        RuntimeError: If the file needs unsafe unpickling and
            ``trust_checkpoint`` is False.
    """
    if sha256 is not None and _file_sha256(path) == sha256:
        return torch.load(path, map_location=map_location, weights_only=False)
    if trust_checkpoint:
        logger.warning(
            "Loading '%s' with weights_only=False (trust_checkpoint=True).", path
        )
        return torch.load(path, map_location=map_location, weights_only=False)
    try:
        with _safe_globals():
            return torch.load(path, map_location=map_location, weights_only=True)
    except pickle.UnpicklingError as exc:
        raise RuntimeError(
            f"'{path}' cannot be loaded safely. If you trust where it came from, pass "
            "trust_checkpoint=True (CLI: --trust-checkpoint); this allows the file to "
            f"run code.\n{exc}"
        ) from exc


def load_weights(
    model: nn.Module,
    state_dict: dict,
    allow_missing: Sequence[str] = (),
    allow_unexpected: Sequence[str] = (),
) -> None:
    """Load ``state_dict`` into ``model``, failing on any unexplained mismatch.

    Args:
        model: Target module.
        state_dict: Weights keyed like ``model.state_dict()``.
        allow_missing: Key prefixes that may be absent from the checkpoint.
        allow_unexpected: Key prefixes the checkpoint may carry that the model
            does not use.

    Raises:
        RuntimeError: On other missing or unexpected keys, or a shape mismatch.
    """
    result = model.load_state_dict(state_dict, strict=False)

    def _unexplained(keys: Iterable[str], allowed: Sequence[str]) -> list:
        return [k for k in keys if not k.startswith(tuple(allowed))]

    # A module registered under two names appears as two keys; either one loads it.
    live = model.state_dict(keep_vars=True)
    loaded = {id(live[k]) for k in state_dict if k in live}
    missing = [
        k
        for k in _unexplained(result.missing_keys, allow_missing)
        if id(live[k]) not in loaded
    ]
    unexpected = _unexplained(result.unexpected_keys, allow_unexpected)
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint does not match {type(model).__name__}. "
            f"{len(missing)} missing key(s): {missing[:5]}; "
            f"{len(unexpected)} unexpected key(s): {unexpected[:5]}. "
            "Check that the variant matches the checkpoint."
        )
