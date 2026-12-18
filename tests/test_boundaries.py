import os
from pathlib import Path

import geopandas as gpd
import pytest
from dotenv import load_dotenv
from shapely.geometry import Polygon, box
from sqlalchemy import create_engine, text

from agriflood.core.config import Event
from agriflood.data.boundaries import (
    derive_bbox,
    event_aoi,
    select_districts,
    upsert_boundaries,
    write_catalog,
)

ROOT = Path(__file__).resolve().parents[1]


def _gdf() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "shapeName": ["A", "B", "C", "C"],
            "shapeID": ["a1", "b1", "c1", "c2"],
            "shapeGroup": ["IND"] * 4,
            "geometry": [
                box(80, 16, 81, 17),
                box(81, 17, 82, 18),
                box(0, 0, 1, 1),
                box(2, 2, 3, 3),
            ],
        },
        crs="EPSG:4326",
    )


def _event(**kw: object) -> Event:
    base: dict[str, object] = {
        "name": "t",
        "role": "primary",
        "pre_flood": ("2022-07-01", "2022-07-02"),
        "flood": ("2022-07-10", "2022-07-12"),
        "kharif": ("2022-06-01", "2022-10-31"),
    }
    return Event.model_validate({**base, **kw})


def test_select_and_bbox_with_buffer() -> None:
    sel = select_districts(_gdf(), ["A", "B"])
    assert derive_bbox(sel) == (80.0, 16.0, 82.0, 18.0)
    assert derive_bbox(sel, 0.5) == (79.5, 15.5, 82.5, 18.5)


def test_missing_and_ambiguous_names_fail() -> None:
    with pytest.raises(ValueError, match="matched 0"):
        select_districts(_gdf(), ["Nope"])
    with pytest.raises(ValueError, match="matched 2"):
        select_districts(_gdf(), ["C"])


def test_event_aoi_derived_vs_explicit() -> None:
    bbox, sel = event_aoi(_event(districts=["A"], aoi_buffer_deg=0.1), _gdf())
    assert bbox == pytest.approx((79.9, 15.9, 81.1, 17.1)) and sel is not None
    bbox2, sel2 = event_aoi(_event(bbox=(1, 2, 3, 4)), _gdf())
    assert bbox2 == (1, 2, 3, 4) and sel2 is None


def test_write_catalog_is_deterministic(tmp_path: Path) -> None:
    p = tmp_path / "c.json"
    write_catalog([{"b": 1, "a": 2}], p)
    first = p.read_text(encoding="utf-8")
    write_catalog([{"a": 2, "b": 1}], p)
    assert p.read_text(encoding="utf-8") == first


@pytest.mark.docker
def test_upsert_idempotent_and_gist_index() -> None:
    load_dotenv(ROOT / ".env")
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.skip("DATABASE_URL not set")
    engine = create_engine(url, connect_args={"connect_timeout": 2})
    try:
        with engine.connect() as c:
            c.execute(text("select 1 from admin_boundaries limit 1"))
    except Exception as exc:
        pytest.skip(f"PostGIS stack/migration not available: {type(exc).__name__}")
    g = gpd.GeoDataFrame(
        {
            "shapeName": ["T"],
            "shapeID": ["test-shape-1"],
            "shapeGroup": ["IND"],
            "geometry": [Polygon([(0, 0), (1, 0), (1, 1)])],
        },
        crs="EPSG:4326",
    )
    try:
        upsert_boundaries(engine, g, "ADM2", "u")
        upsert_boundaries(engine, g, "ADM2", "u")
        with engine.connect() as c:
            n = c.execute(
                text("select count(*) from admin_boundaries where shape_id='test-shape-1'")
            ).scalar_one()
            idx = (
                c.execute(
                    text("select indexdef from pg_indexes where tablename='admin_boundaries'")
                )
                .scalars()
                .all()
            )
        assert n == 1
        assert any("gist" in i.lower() for i in idx)
    finally:
        with engine.begin() as c:
            c.execute(text("delete from admin_boundaries where shape_id='test-shape-1'"))
