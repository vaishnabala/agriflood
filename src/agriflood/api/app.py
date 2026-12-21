"""FastAPI service over the flood results in PostGIS.

Run: uv run uvicorn agriflood.api.app:create_app --factory --port 8080
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field, field_validator, model_validator
from shapely.geometry import shape

from agriflood.api import db
from agriflood.core.config import load_events

ROOT = Path(__file__).resolve().parents[3]
MAX_AOI_DEG2 = 1.0  # about 110 km x 110 km in India
Level = Literal["ADM2", "ADM3"]
Order = Literal["flooded_cropland_ha", "pct_cropland_flooded", "flooded_ha", "name"]
Limit = Annotated[int, Query(ge=1, le=500)]
Offset = Annotated[int, Query(ge=0)]


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        self.status, self.code, self.message = status, code, message


class AnalysisRequest(BaseModel):
    """Impact inside a user polygon, over an already processed flood map."""

    event: str
    method: str = "otsu"
    start_date: date
    end_date: date
    aoi: dict[str, Any] = Field(description="GeoJSON Polygon or MultiPolygon, WGS84")

    @field_validator("aoi")
    @classmethod
    def _geometry(cls, v: dict[str, Any]) -> dict[str, Any]:
        if v.get("type") not in ("Polygon", "MultiPolygon"):
            raise ValueError("aoi must be a GeoJSON Polygon or MultiPolygon")
        try:
            geom = shape(v)
        except Exception as exc:
            raise ValueError(f"aoi is not readable GeoJSON: {exc}") from exc
        if geom.is_empty or not geom.is_valid:
            raise ValueError("aoi geometry is empty or invalid (self-intersection?)")
        w, s, e, n = geom.bounds
        if not (-180 <= w <= e <= 180 and -90 <= s <= n <= 90):
            raise ValueError("aoi coordinates must be longitude/latitude")
        if geom.area > MAX_AOI_DEG2:
            raise ValueError(f"aoi too large (limit {MAX_AOI_DEG2} square degrees)")
        return v

    @model_validator(mode="after")
    def _dates(self) -> AnalysisRequest:
        ev = load_events().events.get(self.event)
        if ev is None:
            raise ValueError(f"unknown event {self.event!r}")
        if self.start_date > self.end_date:
            raise ValueError("start_date is after end_date")
        first, last = ev.flood
        if self.end_date < first or self.start_date > last:
            raise ValueError(f"dates must overlap the processed flood window {first}..{last}")
        return self


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


def map_layers(event: str, catalog: Path | None = None) -> list[dict[str, str]]:
    path = catalog or ROOT / "data" / "catalog" / "cog_objects.json"
    if not path.exists():
        return []
    port = os.environ.get("TITILER_PORT", "8000")
    base = f"http://localhost:{port}/cog/tiles/WebMercatorQuad/{{z}}/{{x}}/{{y}}.png"
    out = []
    for obj in json.loads(path.read_text("utf-8")):
        parts = obj["key"].split("/")
        if len(parts) < 3 or parts[1] != event:
            continue
        name = parts[-1].removesuffix(".tif")
        if name.startswith("s1_"):
            # int16 in 0.01 dB: show VV from -25 to 0 dB
            label, style = "SAR VV " + name.split("_")[1], "bidx=1&rescale=-2500,0"
        elif name == "classes":
            label, style = "Flood classes", (
                "bidx=1&colormap=%7B%221%22%3A%5B230%2C57%2C70%2C255%5D%2C"
                "%222%22%3A%5B29%2C53%2C87%2C255%5D%2C%220%22%3A%5B0%2C0%2C0%2C0%5D%7D"
            )  # fmt: skip
        elif name.startswith("s2_"):
            label, style = "NDVI " + name[3:], "bidx=1&rescale=-2000,9000&colormap_name=rdylgn"
        else:
            continue
        out.append({"name": name, "label": label, "url": f"{base}?url={obj['uri']}&{style}"})
    return sorted(out, key=lambda x: x["name"])


def create_app(database_url: str | None = None) -> FastAPI:
    load_dotenv(ROOT / ".env")
    url = database_url or os.environ["DATABASE_URL"]

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.engine = db.make_engine(url)
        yield
        await app.state.engine.dispose()

    app = FastAPI(title="AgriFlood", version="0.1.0", lifespan=lifespan)

    @app.exception_handler(ApiError)
    async def api_error(_: Request, exc: ApiError) -> JSONResponse:
        return _error(exc.status, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        msg = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        return _error(422, "invalid_request", msg)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/events")
    async def list_events(request: Request) -> list[dict[str, Any]]:
        return await db.events(request.app.state.engine)

    @app.get("/events/{event}/impact")
    async def event_impact(
        request: Request, event: str, method: str = "otsu", level: Level = "ADM2",
        order: Order = "flooded_cropland_ha", min_pct: float | None = None,
        limit: Limit = 50, offset: Offset = 0,
    ) -> dict[str, Any]:  # fmt: skip
        items = await db.impact(
            request.app.state.engine, event, method, level, order=order, min_pct=min_pct,
            limit=limit, offset=offset,
        )  # fmt: skip
        return {"items": items, "limit": limit, "offset": offset}

    @app.get("/regions/{shape_id}/impact")
    async def region_impact(request: Request, shape_id: str) -> list[dict[str, Any]]:
        rows = await db.region(request.app.state.engine, shape_id)
        if not rows:
            raise ApiError(404, "not_found", "no impact results for that region")
        return rows

    @app.get("/events/{event}/layers")
    async def layers(event: str) -> list[dict[str, str]]:
        """Tile URL templates for the COGs of this event that were uploaded to MinIO."""
        return map_layers(event)

    @app.get("/events/{event}/districts.geojson")
    async def districts(request: Request, event: str, method: str = "otsu") -> Response:
        fc = await db.districts_geojson(request.app.state.engine, event, method)
        return Response(fc, media_type="application/geo+json")

    @app.get("/events/{event}/flood.geojson")
    async def flood(
        request: Request, event: str, method: str = "otsu",
        bbox: str | None = None, limit: Annotated[int, Query(ge=1, le=20000)] = 2000,
        offset: Offset = 0,
    ) -> Response:  # fmt: skip
        box = None
        if bbox is not None:
            try:
                w, s, e, n = (float(v) for v in bbox.split(","))
            except ValueError as exc:
                raise ApiError(422, "invalid_request", "bbox must be 'w,s,e,n'") from exc
            box = (w, s, e, n)
        fc = await db.flood_geojson(
            request.app.state.engine, event, method, bbox=box, limit=limit, offset=offset
        )
        return Response(fc, media_type="application/geo+json")

    async def run_job(job_id: str, req: AnalysisRequest) -> None:
        engine = app.state.engine
        try:
            await db.set_analysis(engine, job_id, "running")
            result = await db.aoi_impact(engine, req.event, req.method, json.dumps(req.aoi))
            await db.set_analysis(engine, job_id, "done", result=json.dumps(result))
        except Exception as exc:  # recorded on the job; the client polls for it
            await db.set_analysis(engine, job_id, "failed", error=f"{type(exc).__name__}: {exc}")

    @app.post("/analyses", status_code=202)
    async def create(
        request: Request, body: AnalysisRequest, tasks: BackgroundTasks
    ) -> dict[str, str]:
        job_id = str(uuid.uuid4())
        await db.create_analysis(request.app.state.engine, job_id, body.model_dump_json())
        tasks.add_task(run_job, job_id, body)
        return {"id": job_id, "status": "queued"}

    @app.get("/analyses/{job_id}")
    async def get_job(request: Request, job_id: uuid.UUID) -> dict[str, Any]:
        row = await db.get_analysis(request.app.state.engine, str(job_id))
        if row is None:
            raise ApiError(404, "not_found", "no such analysis")
        for key in ("request", "result"):
            if isinstance(row[key], str):
                row[key] = json.loads(row[key])
        return row

    @app.get("/")
    async def dashboard() -> FileResponse:
        return FileResponse(ROOT / "dashboard" / "index.html")

    return app
