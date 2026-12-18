"""Search Planetary Computer for every event and write data/catalog/<event>.json.

Usage: uv run python scripts/build_catalog.py
Needs data/raw/boundaries/IND-ADM2_simplified.geojson (run scripts/load_boundaries.py first).
"""

from pathlib import Path

from pystac_client import Client

from agriflood.core.config import load_events
from agriflood.data.boundaries import event_aoi, load_boundaries
from agriflood.data.stac import (
    STAC_API,
    build_catalog,
    event_queries,
    search_items,
    write_event_catalog,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    gdf = load_boundaries(ROOT / "data" / "raw" / "boundaries" / "IND-ADM2_simplified.geojson")
    client = Client.open(STAC_API)
    for key, ev in load_events().events.items():
        bbox, _ = event_aoi(ev, gdf)
        queries = event_queries(ev, bbox)
        found = {name: search_items(q, client) for name, q in queries.items()}
        path = write_event_catalog(
            build_catalog(key, bbox, queries, found), ROOT / "data" / "catalog"
        )
        print(key, {n: len(v) for n, v in found.items()}, "->", path.name)


if __name__ == "__main__":
    main()
