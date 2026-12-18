"""Scratch/temp location on the data drive (C: is small on the dev machine).

``AGRIFLOOD_TMP`` (from .env) wins; default is ``data/tmp`` inside the repo (git-ignored).
Python's ``tempfile``, GDAL and dask spill files are all pointed there.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def scratch_dir() -> Path:
    raw = os.environ.get("AGRIFLOOD_TMP")
    path = Path(raw) if raw else REPO_ROOT / "data" / "tmp"
    path.mkdir(parents=True, exist_ok=True)
    return path


def configure_scratch() -> Path:
    """Point tempfile, GDAL and dask temp files at the scratch dir. Returns it."""
    path = scratch_dir()
    tempfile.tempdir = str(path)
    os.environ["TMP"] = os.environ["TEMP"] = str(path)
    os.environ.setdefault("CPL_TMPDIR", str(path))  # GDAL temporary files
    try:
        import dask

        dask.config.set({"temporary-directory": str(path)})
    except ImportError:  # pragma: no cover - dask is a dependency, but keep core importable
        pass
    return path
