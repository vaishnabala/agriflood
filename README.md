# AgriFlood

SAR + optical flood mapping and crop-impact monitoring for India. For a flood event, the project maps
flood water from Sentinel-1 SAR (fused with Sentinel-2 where cloud-free), finds cropland, and reports
**flooded cropland hectares per district and sub-district**.

Primary event: Godavari floods, July 2022. Domain-shift test: Assam (Brahmaputra) floods, June 2022.
Event AOIs and dates live in [config/events.yaml](config/events.yaml).

> Status: **Phase 0 (setup and guardrails) complete.** No data or models yet.

## Quick start (Windows, uv, Docker)

```powershell
copy .env.example .env          # then edit the passwords
uv sync
docker compose up -d --wait    # PostGIS, MinIO, TiTiler, MLflow
uv run alembic upgrade head
uv run pytest -v
uv run ruff check .
uv run mypy
```

Host ports (override in `.env`): PostGIS 5433, MinIO 9000/9001, TiTiler 8000, MLflow 5000.

## Layout

See `src/agriflood/` (core, data, preprocess, baselines, models, timeseries, inference, analytics, api, agent),
`config/`, `migrations/`, `tests/`, `docs/`.

## Data credits and licences (planned use)

Sentinel-1/2 (Copernicus, free and open), Microsoft Planetary Computer STAC, Sen1Floods11, ESA WorldCover,
JRC Global Surface Water, geoBoundaries. Details and exact licences are added in Phase 1.

## Results

Not available yet.
