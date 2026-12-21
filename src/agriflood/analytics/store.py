"""Idempotent load of impact rows and flood polygons into PostGIS."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from sqlalchemy import Engine, text

IMPACT_COLS = (
    "shape_id", "region_ha", "observed_ha", "flooded_ha", "cropland_observed_ha",
    "flooded_cropland_ha", "pct_cropland_flooded", "observed_frac",
)  # fmt: skip


def replace_results(
    engine: Engine,
    event: str,
    method: str,
    impact: Iterable[dict[str, Any]],
    polygons: Iterable[tuple[str, float]] = (),
) -> tuple[int, int]:
    """Delete-then-insert for (event, method) in one transaction. polygons: (WKT 4326, ha)."""
    rows = [{**{c: r[c] for c in IMPACT_COLS}, "event": event, "method": method} for r in impact]
    polys = [{"event": event, "method": method, "wkt": w, "ha": ha} for w, ha in polygons]
    key = {"event": event, "method": method}
    cols = ("event", "method", *IMPACT_COLS)
    insert = text(
        f"INSERT INTO region_impact ({', '.join(cols)}) VALUES ({', '.join(':' + c for c in cols)})"
    )
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM region_impact WHERE event=:event AND method=:method"), key)
        conn.execute(text("DELETE FROM flood_polygons WHERE event=:event AND method=:method"), key)
        if rows:
            conn.execute(insert, rows)
        if polys:
            conn.execute(
                text(
                    "INSERT INTO flood_polygons (event, method, area_ha, geom) "
                    "VALUES (:event, :method, :ha, ST_GeomFromText(:wkt, 4326))"
                ),
                polys,
            )
    return len(rows), len(polys)
