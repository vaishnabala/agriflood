"""The agent's only access to data: typed functions over parameterised SQL. No free-form SQL."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from langchain_core.tools import BaseTool, StructuredTool
from sqlalchemy.ext.asyncio import AsyncEngine

from agriflood.api import db
from agriflood.api.app import AnalysisRequest, map_layers

Level = Literal["district", "sub-district"]
_LEVEL = {"district": "ADM2", "sub-district": "ADM3"}
_FIELDS = (
    "name", "flooded_ha", "flooded_cropland_ha", "cropland_observed_ha", "pct_cropland_flooded",
    "observed_frac",
)  # fmt: skip


def _slim(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: r[k] for k in _FIELDS} for r in rows]


def _dump(payload: Any, source: str) -> str:
    return json.dumps({"source": source, "data": payload}, default=str)


def make_tools(
    engine: AsyncEngine,
    *,
    method: str = "otsu",
    confirm: Callable[[AnalysisRequest], bool] = lambda _: False,
    run_analysis: Callable[[AnalysisRequest], Awaitable[dict[str, Any]]] | None = None,
) -> list[BaseTool]:
    """``confirm`` asks the human; the default refuses, so nothing starts unasked."""
    source = f"PostGIS region_impact (method={method})"

    async def list_events() -> str:
        """List the flood events that have results."""
        return _dump(await db.events(engine), source)

    async def region_impact(event: str, name: str, level: Level = "district") -> str:
        """Flood figures for one district or sub-district, by name."""
        rows = await db.impact(engine, event, method, _LEVEL[level], name_like=name, limit=10)
        return _dump(_slim(rows), source)

    async def top_affected_regions(
        event: str, level: Level = "district", limit: int = 5,
        order: Literal["flooded_cropland_ha", "pct_cropland_flooded"] = "flooded_cropland_ha",
        min_pct_cropland_flooded: float | None = None, within_district: str | None = None,
    ) -> str:  # fmt: skip
        """Rank regions by flooding; optionally only those above a % of cropland flooded, or
        sub-districts inside one district."""
        rows = await db.impact(
            engine, event, method, _LEVEL[level], order=order, min_pct=min_pct_cropland_flooded,
            district=within_district, limit=max(1, min(limit, 25)),
        )  # fmt: skip
        return _dump(_slim(rows), source)

    async def compare_events(event_a: str, event_b: str) -> str:
        """Total flooded area and flooded cropland of two events (district totals)."""
        out = [await db.totals(engine, e, method) for e in (event_a, event_b)]
        return _dump(out, source)

    async def get_map_layer_url(event: str, layer: str = "classes") -> str:
        """Tile URL of a map layer of an event ('classes' is the flood map)."""
        found = map_layers(event)
        hit = [x for x in found if x["name"] == layer]
        return _dump(hit[0] if hit else {"available": [x["name"] for x in found]}, "COG catalog")

    async def run_new_analysis(event: str, start_date: str, end_date: str, aoi_geojson: str) -> str:
        """Compute flooded area inside a custom polygon. Starts a job: needs user confirmation."""
        request = AnalysisRequest.model_validate({
            "event": event, "method": method, "start_date": start_date, "end_date": end_date,
            "aoi": json.loads(aoi_geojson),
        })  # fmt: skip
        if not confirm(request):
            return _dump({"status": "not started: the user did not confirm"}, "guardrail")
        if run_analysis is None:
            return _dump({"status": "not started: no job runner configured"}, "guardrail")
        return _dump(await run_analysis(request), "analysis job")

    functions = (
        list_events, region_impact, top_affected_regions, compare_events, get_map_layer_url,
        run_new_analysis,
    )  # fmt: skip
    return [
        StructuredTool.from_function(coroutine=f, name=f.__name__, description=f.__doc__)
        for f in functions
    ]
