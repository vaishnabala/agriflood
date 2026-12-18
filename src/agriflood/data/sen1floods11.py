"""Sen1Floods11 (hand-labelled split): listing, verified download, validation, manifest.

Public GCS bucket ``sen1floods11``. Object listings carry an MD5 (base64) we verify against.
Labels: 1 = water/flood, 0 = non-water, -1 = no data / not labelled.
"""

from __future__ import annotations

import base64
import csv
import json
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import requests

from agriflood.data.download import download_file

BUCKET = "sen1floods11"
LIST_URL = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
OBJECT_URL = f"https://storage.googleapis.com/{BUCKET}/" + "{name}"
HAND_PREFIX = "v1.1/data/flood_events/HandLabeled/"
SPLIT_PREFIX = "v1.1/splits/flood_handlabeled/"
PRODUCTS = ("S1Hand", "S2Hand", "LabelHand", "JRCWaterHand", "S1OtsuLabelHand")
SPLITS = ("train", "valid", "test", "bolivia")
# Band counts and order, from the dataset paper / file inspection (verified by validate_chip).
EXPECTED_BANDS = {
    "S1Hand": 2,
    "S2Hand": 13,
    "LabelHand": 1,
    "JRCWaterHand": 1,
    "S1OtsuLabelHand": 1,
}
MEMORY_RETRIES = 40
GRID_TOL_PIXELS = 1e-6  # transform tolerance as a fraction of a pixel
S1_BAND_ORDER = ("VV", "VH")
S2_BAND_ORDER = (
    "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12",
)  # fmt: skip


def md5_hex(b64: str) -> str:
    return base64.b64decode(b64).hex()


def list_objects(prefix: str, session: requests.Session | None = None) -> list[dict[str, Any]]:
    sess = session or requests.Session()
    out: list[dict[str, Any]] = []
    token: str | None = None
    while True:
        params: dict[str, Any] = {
            "prefix": prefix,
            "maxResults": 1000,
            "fields": "items(name,size,md5Hash),nextPageToken",
        }
        if token:
            params["pageToken"] = token
        r = sess.get(LIST_URL, params=params, timeout=60)
        r.raise_for_status()
        body = r.json()
        out += body.get("items", [])
        token = body.get("nextPageToken")
        if not token:
            return out


def chip_name(object_name: str) -> str:
    """'.../Bolivia_103757_S1Hand.tif' -> 'Bolivia_103757'."""
    stem = Path(object_name).stem
    return stem.rsplit("_", 1)[0]


def country_of(chip: str) -> str:
    return chip.split("_", 1)[0]


def download_handlabeled(
    dest: Path, products: Iterable[str] = PRODUCTS, workers: int = 4
) -> dict[str, Any]:
    """Download + MD5-verify chips and split CSVs. Idempotent. Returns a provenance record."""
    products = tuple(products)
    objs = [
        o
        for o in list_objects(HAND_PREFIX)
        if o["name"][len(HAND_PREFIX) :].split("/")[0] in products and o["name"].endswith(".tif")
    ]
    objs += [o for o in list_objects(SPLIT_PREFIX) if o["name"].endswith(".csv")]

    def fetch(o: dict[str, Any]) -> str:
        rel = o["name"].removeprefix("v1.1/")
        url = OBJECT_URL.format(name=o["name"])
        want = {"md5": md5_hex(o["md5Hash"])}
        for attempt in range(MEMORY_RETRIES):
            try:
                download_file(url, dest / rel, expected=want)
                return str(o["md5Hash"])
            except MemoryError:  # transient system memory pressure: wait, then resume
                time.sleep(min(15, 1 + attempt))
        raise RuntimeError(f"gave up after {MEMORY_RETRIES} memory-pressure retries: {rel}")

    with ThreadPoolExecutor(workers) as ex:
        hashes = list(ex.map(fetch, objs))
    return {
        "bucket": BUCKET,
        "prefix": HAND_PREFIX,
        "products": list(products),
        "n_objects": len(objs),
        "total_bytes": sum(int(o["size"]) for o in objs),
        "md5_verified": len(hashes),
    }


def read_split(csv_path: Path) -> list[str]:
    """Chip names listed in a split CSV (no header; columns: S1 file, label file)."""
    with open(csv_path, newline="", encoding="utf-8") as f:
        return [chip_name(row[0]) for row in csv.reader(f) if row]


def validate_chip(root: Path, chip: str) -> dict[str, Any]:
    """Check one chip across products: band counts, aligned grid, label values, nodata."""
    base = root / "data" / "flood_events" / "HandLabeled"
    info: dict[str, Any] = {"chip": chip, "country": country_of(chip)}
    grids = []
    for product in PRODUCTS:
        p = base / product / f"{chip}_{product}.tif"
        if not p.exists():
            info[f"{product}_missing"] = True
            continue
        with rasterio.open(p) as ds:
            if ds.count != EXPECTED_BANDS[product]:
                raise ValueError(f"{p.name}: {ds.count} bands, expected {EXPECTED_BANDS[product]}")
            grids.append((ds.crs, ds.transform, ds.shape))
            if product == "S1Hand":
                arr = ds.read()
                info["s1_nan_frac"] = float(np.isnan(arr).mean())
                info["s1_nodata"] = ds.nodata
                info["s1_mean_vv_vh"] = [float(np.nanmean(arr[i])) for i in range(2)]
            elif product == "LabelHand":
                lab = ds.read(1)
                vals = set(np.unique(lab).tolist())
                if not vals <= {-1, 0, 1}:
                    raise ValueError(f"{p.name}: unexpected label values {sorted(vals)}")
                valid = lab != -1
                info["label_nodata"] = ds.nodata
                info["shape"] = list(lab.shape)
                info["crs"] = str(ds.crs)
                info["valid_frac"] = float(valid.mean())
                info["water_frac_of_valid"] = (
                    float((lab[valid] == 1).mean()) if valid.any() else 0.0
                )
    if grids:
        c0, t0, s0 = grids[0]
        for c, t, sh in grids[1:]:
            if c != c0 or sh != s0 or not t0.almost_equals(t, precision=GRID_TOL_PIXELS * t0.a):
                raise ValueError(f"{chip}: products are not on an identical grid")
    return info


def build_manifest(root: Path) -> list[dict[str, Any]]:
    """One row per hand-labelled chip with its split and QA stats (sorted, deterministic)."""
    split_of: dict[str, str] = {}
    for s in SPLITS:
        csv_path = root / "splits" / "flood_handlabeled" / f"flood_{s}_data.csv"
        for chip in read_split(csv_path):
            if chip in split_of:
                raise ValueError(f"{chip} appears in splits {split_of[chip]} and {s}")
            split_of[chip] = s
    rows = [{**validate_chip(root, c), "split": s} for c, s in sorted(split_of.items())]
    return rows


def write_manifest(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=1, sort_keys=True) + "\n", encoding="utf-8")
