"""Load one Sen1Floods11 hand-labelled chip and build pixel features."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import rasterio

from agriflood.baselines.otsu import despeckle_db
from agriflood.data.sen1floods11 import S2_BAND_ORDER
from agriflood.preprocess.s2 import mndwi, ndvi, ndwi

FloatArr = npt.NDArray[np.floating[Any]]
BoolArr = npt.NDArray[np.bool_]

S1_FEATURES = ("vv_db", "vh_db", "vv_minus_vh")
S2_BANDS = ("B3", "B4", "B8", "B11", "B12")
S2_FEATURES = (*S2_BANDS, "ndvi", "ndwi", "mndwi")
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "s1": S1_FEATURES,
    "s2": S2_FEATURES,
    "s1s2": S1_FEATURES + S2_FEATURES,
}


@dataclass
class Chip:
    name: str
    features: dict[str, FloatArr]  # each (h, w)
    water: BoolArr
    valid: BoolArr  # labelled AND S1 finite AND S2 has data: every method scores the same pixels
    permanent: BoolArr

    def matrix(self, names: tuple[str, ...], where: BoolArr) -> FloatArr:
        return np.stack([self.features[n][where] for n in names], axis=1)


def _read(base: Path, product: str, chip: str) -> npt.NDArray[Any]:
    with rasterio.open(base / product / f"{chip}_{product}.tif") as ds:
        arr: npt.NDArray[Any] = ds.read()
    return arr


def load_chip(root: Path, chip: str, *, lee_size: int = 5, jrc_value: int = 1) -> Chip:
    base = root / "data" / "flood_events" / "HandLabeled"
    s1 = _read(base, "S1Hand", chip).astype(np.float32)  # already dB (VV, VH)
    s2 = _read(base, "S2Hand", chip)  # L1C DN, reflectance x 10000
    label = _read(base, "LabelHand", chip)[0]
    jrc = _read(base, "JRCWaterHand", chip)[0]

    finite = np.isfinite(s1).all(axis=0)
    vv, vh = despeckle_db(s1[0], lee_size), despeckle_db(s1[1], lee_size)
    refl = {b: s2[S2_BAND_ORDER.index(b)].astype(np.float32) / 10000.0 for b in S2_BANDS}
    feats: dict[str, FloatArr] = {"vv_db": vv, "vh_db": vh, "vv_minus_vh": vv - vh, **refl}
    feats["ndvi"] = ndvi(refl["B8"], refl["B4"])
    feats["ndwi"] = ndwi(refl["B3"], refl["B8"])
    feats["mndwi"] = mndwi(refl["B3"], refl["B11"])
    for k in ("ndvi", "ndwi", "mndwi"):
        feats[k] = np.nan_to_num(feats[k])
    valid = (label != -1) & finite & (s2.max(axis=0) > 0)
    return Chip(chip, feats, label == 1, np.asarray(valid), np.asarray(jrc == jrc_value))
