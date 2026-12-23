"""Run the Earth Engine flood map for an event.

Needs EE_PROJECT in .env and a completed `earthengine authenticate`.
Usage: uv run python scripts/gee_flood.py godavari_2022 [--export]
Requires EE_PROJECT in .env and `uv run earthengine authenticate`.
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


def main(event: str, export: bool) -> None:
    load_dotenv(ROOT / ".env")
    ee.Initialize(project=os.environ["EE_PROJECT"])
    ev = load_events().events[event]
    gdf = load_boundaries(ROOT / "data" / "raw" / "boundaries" / "IND-ADM2_simplified.geojson")
    _, sel = event_aoi(ev, gdf)
    assert sel is not None
    districts = ee.FeatureCollection(
        [
            ee.Feature(ee.Geometry(mapping(r.geometry)), {"name": r.shapeName})
            for r in sel.itertuples()
        ]
    )  # fmt: skip
    aoi = districts.geometry()
    before, during = (
        gf.speckle(ee, gf.s1_mosaic(ee, aoi, (str(a), str(b)))) for a, b in (ev.pre_flood, ev.flood)
    )
    histogram = during.select("VV").reduceRegion(
        reducer=ee.Reducer.histogram(256, 0.1), geometry=aoi, scale=100, maxPixels=1e9,
        bestEffort=True,
    ).get("VV")  # fmt: skip
    threshold = gf.otsu_from_histogram(ee, histogram)
    flood = gf.flood_image(ee, before, during, threshold, gf.permanent_water(ee))
    areas = gf.area_per_district(ee, flood, districts).getInfo()
    result = {
        "event": event,
        "threshold_db": threshold.getInfo(),
        "flooded_ha": {f["properties"]["name"]: f["properties"]["sum"] for f in areas["features"]},
    }
    path = ROOT / "data" / "catalog" / f"{event}_gee.json"
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(result)
    if export:
        gf.export_flood(ee, flood, aoi, f"{event}_flood_gee")
        print("export task started: see https://code.earthengine.google.com/tasks")


if __name__ == "__main__":
    main(sys.argv[1], "--export" in sys.argv)
