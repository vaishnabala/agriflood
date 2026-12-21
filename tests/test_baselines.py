from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from agriflood.baselines.chips import FEATURE_SETS, load_chip
from agriflood.baselines.metrics import Counts, count
from agriflood.baselines.otsu import best_global_threshold, chip_threshold, otsu_threshold


def test_otsu_separates_two_modes() -> None:
    rng = np.random.default_rng(0)
    v = np.concatenate([rng.normal(-20, 1, 500), rng.normal(-8, 1, 2000)])
    assert -17 < otsu_threshold(v) < -11


def test_chip_threshold_falls_back_on_unimodal_land() -> None:
    land = np.random.default_rng(0).normal(-8, 1, 3000)
    assert chip_threshold(land, (-22, -10), -15.0) == (-15.0, False)


def test_global_threshold_maximises_iou() -> None:
    edges = np.arange(0.0, 5.0)
    water = np.array([50, 40, 1, 0])
    land = np.array([0, 1, 60, 90])
    assert best_global_threshold(water, land, edges) == 2.0


def test_counts_pool_and_undefined_is_none() -> None:
    truth = np.array([True, True, False, False])
    pred = np.array([True, False, True, False])
    c = count(pred, truth, np.array([True, True, True, True]))
    assert (c.tp, c.fp, c.fn, c.tn) == (1, 1, 1, 1)
    assert (c + c).scores()["iou"] == round(1 / 3, 4)
    assert Counts(tn=5).scores()["iou"] is None


def test_load_chip_masks_and_features(tmp_path: Path) -> None:
    base = tmp_path / "data" / "flood_events" / "HandLabeled"
    s1 = np.full((2, 8, 8), -10.0, np.float32)
    s1[:, 0, 0] = np.nan
    s2 = np.full((13, 8, 8), 2000, np.uint16)
    s2[:, 0, 1] = 0
    label = np.zeros((1, 8, 8), np.int16)
    label[0, 0, 2] = -1
    label[0, 1, :] = 1
    jrc = np.zeros((1, 8, 8), np.uint8)
    jrc[0, 1, 0] = 1
    for product, arr in (
        ("S1Hand", s1),
        ("S2Hand", s2),
        ("LabelHand", label),
        ("JRCWaterHand", jrc),
    ):
        (base / product).mkdir(parents=True)
        with rasterio.open(
            base / product / f"X_1_{product}.tif", "w", driver="GTiff", width=8, height=8,
            count=arr.shape[0], dtype=arr.dtype, crs="EPSG:4326",
            transform=from_origin(0, 1, 1e-4, 1e-4),
        ) as ds:  # fmt: skip
            ds.write(arr)
    chip = load_chip(tmp_path, "X_1", lee_size=3)
    assert not chip.valid[0, 0] and not chip.valid[0, 1] and not chip.valid[0, 2]
    assert chip.valid[2, 2] and chip.water[1, 1] and chip.permanent[1, 0]
    assert chip.matrix(FEATURE_SETS["s1s2"], chip.valid).shape == (chip.valid.sum(), 11)
