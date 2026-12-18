"""Fetch geoBoundaries (India), load into PostGIS, print event AOIs.

Usage: uv run python scripts/load_boundaries.py ADM2 [ADM3 ...]
"""

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine

from agriflood.core.config import load_events
from agriflood.data.boundaries import (
    event_aoi,
    fetch_boundaries,
    load_boundaries,
    upsert_boundaries,
    write_catalog,
)

ROOT = Path(__file__).resolve().parents[1]


def main(levels: list[str]) -> None:
    load_dotenv(ROOT / ".env")
    engine = create_engine(os.environ["DATABASE_URL"])
    records = []
    for level in levels:
        path, rec = fetch_boundaries("IND", level, ROOT / "data" / "raw" / "boundaries")
        gdf = load_boundaries(path)
        rec["loaded_rows"] = upsert_boundaries(engine, gdf, level, rec["url"])
        records.append(rec)
        print(level, rec["loaded_rows"], "rows", rec["sha256"][:12])
        if level == "ADM2":
            for key, ev in load_events().events.items():
                bbox, sel = event_aoi(ev, gdf)
                print(
                    key, [round(v, 3) for v in bbox], None if sel is None else len(sel), "districts"
                )
    write_catalog(records, ROOT / "data" / "catalog" / "boundaries.json")
    print(json.dumps(records, indent=1)[:600])


if __name__ == "__main__":
    main(sys.argv[1:] or ["ADM2"])
