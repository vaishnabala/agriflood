"""Per-district diagnostics for the Earth Engine flood map: VV Otsu per district vs the global
threshold, and how much the permanent-water (JRC) mask removed. Observation only: nothing is tuned.

Usage: uv run python scripts/gee_diagnose.py godavari_2022
"""

import json
import os
import sys
from pathlib import Path

import ee
from dotenv import load_dotenv
from shapely.geometry import mapping

from agriflood.core.config import load_events
from agriflood.data.boundaries import event_aoi, load_boundaries
from agriflood.gee import flood as gf

ROOT = Path(__file__).resolve().parents[1]


def main(event: str) -> None:
    load_dotenv(ROOT / ".env")
    ee.Initialize(project=os.environ["EE_PROJECT"])
    ev = load_events().events[event]
    gdf = load_boundaries(ROOT / "data" / "raw" / "boundaries" / "IND-ADM2_simplified.geojson")
    _, sel = event_aoi(ev, gdf)
    assert sel is not None
    saved = json.loads((ROOT / "data" / "catalog" / f"{event}_gee.json").read_text())
    before, during = (
        gf.speckle(ee, gf.s1_mosaic(ee, ee.Geometry(mapping(sel.unary_union)), (str(a), str(b))))
        for a, b in (ev.pre_flood, ev.flood)
    )  # fmt: skip
    perm = gf.permanent_water(ee)
    out: dict[str, dict[str, float | None]] = {}
    for r in sel.itertuples():
        geom = ee.Geometry(mapping(r.geometry))
        hist = during.select("VV").reduceRegion(
            reducer=ee.Reducer.histogram(256, 0.1), geometry=geom, scale=100, maxPixels=1e9,
            bestEffort=True,
        ).get("VV")  # fmt: skip
        stats = during.select("VV").reduceRegion(
            reducer=ee.Reducer.percentile([5, 50, 95]), geometry=geom, scale=100,
            maxPixels=1e9, bestEffort=True,
        )  # fmt: skip
        thr = float(gf.otsu_from_histogram(ee, hist).getInfo())
        thr_global = saved["threshold_db"]
        water = during.select("VV").lt(thr_global)
        ha = ee.Image.pixelArea().divide(10_000)
        removed = water.And(perm).multiply(ha).reduceRegion(
            reducer=ee.Reducer.sum(), geometry=geom, scale=10, maxPixels=1e10, tileScale=4,
        ).get("VV")  # fmt: skip
        total = water.multiply(ha).reduceRegion(
            reducer=ee.Reducer.sum(), geometry=geom, scale=10, maxPixels=1e10, tileScale=4,
        ).get("VV")  # fmt: skip
        s = stats.getInfo()
        out[r.shapeName] = {
            "otsu_district_db": thr,
            "otsu_global_db": thr_global,
            "vv_p5": s.get("VV_p5"),
            "vv_p50": s.get("VV_p50"),
            "vv_p95": s.get("VV_p95"),
            "water_ha_global_threshold": total.getInfo(),
            "removed_by_jrc_ha": removed.getInfo(),
        }
        print(r.shapeName, out[r.shapeName], flush=True)
    path = ROOT / "data" / "catalog" / f"{event}_gee_diagnosis.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
