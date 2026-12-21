"""Window readers over aligned int16 dB COGs, with halo so filtering has no seams."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import rasterio
from rasterio.windows import Window

from agriflood.preprocess.s1 import int16_to_db

Arr = npt.NDArray[Any]


def read_halo(path: Path, w: Window, halo: int, band: int = 1) -> Arr:
    """(h + 2*halo, w + 2*halo) dB array around window ``w``; outside the raster is NaN."""
    big = Window(w.col_off - halo, w.row_off - halo, w.width + 2 * halo, w.height + 2 * halo)
    with rasterio.open(path) as ds:
        q = ds.read(band, window=big, boundless=True, fill_value=ds.nodata)
        nodata = int(ds.nodata)
    return int16_to_db(np.asarray(q, np.int16), 0.01, nodata)


def crop_halo(a: Arr, halo: int) -> Arr:
    return a[halo:-halo, halo:-halo] if halo else a


def sample_db(path: Path, step: int = 8, band: int = 1) -> Arr:
    """Finite dB values from a decimated read (for scene statistics and Otsu)."""
    with rasterio.open(path) as ds:
        q = ds.read(band, out_shape=(ds.height // step, ds.width // step))
        nodata = int(ds.nodata)
    db = int16_to_db(np.asarray(q, np.int16), 0.01, nodata)
    return np.asarray(db[np.isfinite(db)], np.float32)
