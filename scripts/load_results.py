"""Load map_flood.py outputs into PostGIS.

Usage: uv run python scripts/load_results.py <event> [--method otsu]
"""

import json
import os
import sys
from pathlib import Path

import geopandas as gpd
from dotenv import load_dotenv
from sqlalchemy import create_engine

from agriflood.analytics.store import replace_results

ROOT = Path(__file__).resolve().parents[1]


def main(event: str, method: str) -> None:
    load_dotenv(ROOT / ".env")
    data = json.loads(
        (ROOT / "data" / "catalog" / f"{event}_impact_{method}.json").read_text("utf-8")
    )
    impact = [r for level in data["impact"].values() for r in level]
    gpkg = ROOT / "data" / "interim" / "results" / event / method / "polygons.gpkg"
    polys: list[tuple[str, float]] = []
    if gpkg.exists():
        gdf = gpd.read_file(gpkg)
        polys = [(g.wkt, float(a)) for g, a in zip(gdf.geometry, gdf["area_ha"], strict=True)]
    engine = create_engine(os.environ["DATABASE_URL"])
    n_rows, n_polys = replace_results(engine, event, method, impact, polys)
    print(f"{event}/{method}: {n_rows} region rows, {n_polys} polygons loaded")


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0], args[args.index("--method") + 1] if "--method" in args else "otsu")
