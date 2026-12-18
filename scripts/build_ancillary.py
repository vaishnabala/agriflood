"""Clip WorldCover (2021) and JRC GSW occurrence to each event AOI -> COGs + catalog.

Usage: uv run python scripts/build_ancillary.py [event_key ...]
Outputs: data/interim/cogs/<event>/{worldcover_2021,jrc_gsw_occurrence}.tif (git-ignored)
         data/catalog/<event>_ancillary.json (committed: item IDs, COG summaries)
"""

import json
import sys
from pathlib import Path

import planetary_computer as pc

from agriflood.core.config import load_events
from agriflood.data.ancillary import JRC_GSW, WORLDCOVER, find_items, mosaic_to_cog, signed_hrefs
from agriflood.data.boundaries import event_aoi, load_boundaries
from agriflood.data.cog import assert_cog, cog_summary

ROOT = Path(__file__).resolve().parents[1]

LAYERS = [
    # name, collection, asset, datetime filter, kind, nodata
    ("worldcover_2021", WORLDCOVER, "map", "2021-01-01/2021-12-31", "categorical", 0),
    ("jrc_gsw_occurrence", JRC_GSW, "occurrence", None, "continuous", 255),
]


def main(keys: list[str]) -> None:
    gdf = load_boundaries(ROOT / "data" / "raw" / "boundaries" / "IND-ADM2_simplified.geojson")
    for key, ev in load_events().events.items():
        if keys and key not in keys:
            continue
        bbox, sel = event_aoi(ev, gdf)
        mask = None if sel is None else sel.geometry.union_all()
        out_dir = ROOT / "data" / "interim" / "cogs" / key
        record: dict[str, object] = {
            "event": key,
            "bbox": [round(v, 4) for v in bbox],
            "masked_to_districts": list(ev.districts),
            "layers": {},
        }
        for name, coll, asset, dtf, kind, nodata in LAYERS:
            items = find_items(coll, bbox, datetime=dtf)
            path = mosaic_to_cog(
                signed_hrefs(items, asset, pc.sign), bbox, out_dir / f"{name}.tif",
                kind=kind, nodata=nodata, mask_geom=mask,
            )  # fmt: skip
            assert_cog(path)
            layers = record["layers"]
            assert isinstance(layers, dict)
            layers[name] = {"items": [i.id for i in items], "cog": cog_summary(path)}
            print(key, name, len(items), "tiles", layers[name]["cog"]["shape"], flush=True)
        (ROOT / "data" / "catalog" / f"{key}_ancillary.json").write_text(
            json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
