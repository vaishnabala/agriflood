# AgriFlood

SAR + optical flood mapping and crop-impact monitoring for India. For a flood event, the project maps
flood water from Sentinel-1 SAR (fused with Sentinel-2 where cloud-free), finds cropland, and reports
**flooded cropland hectares per district and sub-district**.

Primary event: Godavari floods, July 2022. Domain-shift test: Assam (Brahmaputra) floods, June 2022.
Event AOIs and dates live in [config/events.yaml](config/events.yaml).

> Status: **Phase 0 (setup) complete. Phase 1 (data access and catalog) in progress:** district-derived AOIs,
> STAC item catalogs, Sen1Floods11 hand-labelled chips and Assam land-cover/water COGs are in place; Godavari
> COGs are pending. No models yet.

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

- Sentinel-1/2: Copernicus programme data (free and open), accessed through the Microsoft Planetary Computer STAC.
- Sen1Floods11: Bonafilia et al., 2020 (public Google Cloud bucket `sen1floods11`).
- ESA WorldCover 2021 and JRC Global Surface Water: via the Planetary Computer.
- geoBoundaries gbOpen (India, 2021 snapshot): William & Mary geoLab, Open Data Commons Open Database License 1.0.

Licence terms for each source are summarised here from the providers' public statements and must be re-checked
against the original pages before any redistribution of derived data.

## Reproducing the data layer

```powershell
uv run python scripts/load_boundaries.py ADM2 ADM3   # boundaries -> PostGIS, provenance catalog
uv run python scripts/build_catalog.py               # STAC item IDs -> data/catalog/*.json
uv run python scripts/fetch_sen1floods11.py          # MD5-verified chips + manifest (1.7 GB)
uv run python scripts/build_ancillary.py assam_2022  # WorldCover/JRC COGs, masked to districts
uv run python scripts/upload_cogs.py assam_2022      # COGs -> MinIO (served by TiTiler)
```

## Results

Not available yet.
