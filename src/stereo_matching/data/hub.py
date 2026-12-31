"""Download utilities — fetch files and extract archives to a local cache."""

from __future__ import annotations

import logging
import os
import tarfile
import zipfile
from pathlib import Path
from typing import Optional
from urllib.request import Request, urlopen

from tqdm import tqdm

logger = logging.getLogger(__name__)

_DEFAULT_CACHE = Path.home() / ".cache" / "stereo_matching" / "datasets"


def get_cache_dir(name: str = "") -> Path:
    """Return (and create) the cache directory for *name*."""
    base = Path(os.environ.get("STEREO_CACHE_DIR", _DEFAULT_CACHE))
    d = base / name if name else base
    d.mkdir(parents=True, exist_ok=True)
    return d


def download_file(url: str, dest: Path, desc: Optional[str] = None) -> Path:
    """Download *url* to *dest*, skipping if already present.

    A partial download is never left at ``dest``.
    """
    dest = Path(dest)
    if dest.exists():
        logger.debug("Already downloaded: %s", dest)
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    label = desc or dest.name

    # Some hosts (Middlebury among them) refuse urllib's default User-Agent.
    request = Request(url, headers={"User-Agent": "stereo_matching"})
    with urlopen(request, timeout=60) as response, open(tmp, "wb") as handle:
        total = int(response.headers.get("Content-Length") or 0) or None
        with tqdm(total=total, unit="B", unit_scale=True, desc=label) as bar:
            for block in iter(lambda: response.read(1 << 20), b""):
                handle.write(block)
                bar.update(len(block))
    # Checked after the file is closed, so buffered bytes are counted.
    if total is not None and tmp.stat().st_size != total:
        raise OSError(f"Incomplete download of {url}")

    tmp.rename(dest)
    logger.info("Saved to %s", dest)
    return dest


def _is_within_directory(directory: Path, target: Path) -> bool:
    """Check that *target* resolves to a path inside *directory* (no traversal)."""
    try:
        target.resolve().relative_to(directory.resolve())
        return True
    except ValueError:
        return False


def extract_archive(src: Path, dest: Path) -> Path:
    """Extract a .tar.gz / .tgz / .tar.bz2 / .tar / .zip archive to *dest*.

    Rejects archive members whose path would resolve outside *dest*
    (a "zip slip" / path-traversal check) before extracting anything.
    """
    src, dest = Path(src), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    name = src.name.lower()

    logger.info("Extracting %s → %s", src.name, dest)
    if name.endswith((".tar.gz", ".tgz", ".tar.bz2", ".tar")):
        with tarfile.open(src, "r:*") as tf:
            for member in tf.getmembers():
                if not _is_within_directory(dest, dest / member.name):
                    raise ValueError(
                        f"Unsafe path in archive {src.name}: {member.name!r} "
                        "resolves outside the extraction directory"
                    )
            try:
                # filter="data" (Python 3.12+, backported to patched 3.10/3.11)
                # additionally strips permissions/ownership and rejects
                # device/special files — belt-and-suspenders on top of the
                # path check above.
                tf.extractall(dest, filter="data")
            except TypeError:
                tf.extractall(dest)
    elif name.endswith(".zip"):
        with zipfile.ZipFile(src) as zf:
            for entry in zf.namelist():
                if not _is_within_directory(dest, dest / entry):
                    raise ValueError(
                        f"Unsafe path in archive {src.name}: {entry!r} "
                        "resolves outside the extraction directory"
                    )
            zf.extractall(dest)
    else:
        raise ValueError(f"Unsupported archive format: {src}")

    return dest
