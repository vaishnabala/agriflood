# AgriFlood

SAR + optical flood mapping and crop-impact monitoring for India. For a flood event, the project maps
flood water from Sentinel-1 SAR (fused with Sentinel-2 where cloud-free), finds cropland, and reports
**flooded cropland hectares per district and sub-district**.

Primary event: Godavari floods, July 2022. Domain-shift test: Assam (Brahmaputra) floods, June 2022.
Event AOIs and dates live in [config/events.yaml](config/events.yaml).

The pipeline runs from STAC search to dashboard on both events: data catalog, preprocessing on a common 10 m UTM grid,
classical baselines, U-Net and Prithvi-EO-2.0 models, tiled inference, zonal statistics in PostGIS, a FastAPI service with a
MapLibre dashboard, and a GIS agent. Details: [docs/RESULTS.md](docs/RESULTS.md), [docs/DECISIONS.md](docs/DECISIONS.md),
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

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

## Data credits and licences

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
uv run python scripts/build_ancillary.py            # WorldCover/JRC COGs for both events, masked to districts
uv run python scripts/upload_cogs.py                # COGs -> MinIO (served by TiTiler)
```

## Results

Held-out countries (India, Sri-Lanka, Bolivia; 125 Sen1Floods11 hand-labelled chips; seed 42; single run each):

| Model | Test IoU |
| --- | --- |
| Random forest S1+S2 (baseline) | 0.757 |
| U-Net, Sentinel-1 only | 0.597 |
| U-Net, Sentinel-2 only | 0.754 |
| U-Net, early fusion | 0.727 |
| **U-Net, late fusion** | **0.762** |
| Prithvi-EO-2.0 tiny / 100M | 0.715 / 0.727 |

Late fusion falls to 0.453 IoU when Sentinel-2 is hidden. ONNX INT8 is 4x smaller than fp32 (28.9 vs 114.7 MB) at the same
IoU and about 2x slower on this CPU. Calibration on the test chips: ECE 0.011. Label-efficiency, label-noise,
domain-shift, event-map and error-gallery results are in [docs/RESULTS.md](docs/RESULTS.md).

Event impact (SAR Otsu thresholding, not the networks): Godavari July 2022 flooded cropland 106,476 ha over the
observed part of five districts; Assam June 2022 184,491 ha over six districts.

## How to read the figures

- The event figures are SAR-derived estimates of cropland under water on the acquisition date, not damage assessments.
  They have no ground-truth validation: no labelled reference exists for either event.
  Against the state-wide reported crop-area figures they are 1.72x (Assam) and 3.40x (Andhra Pradesh); definitions and possible
  contributors are in [docs/RESULTS.md](docs/RESULTS.md), section 7.
- Earth Engine (GRD) and the local RTC pipeline agree at IoU 0.409 (Godavari) and 0.482 (Assam); the differences in threshold,
  filter, product and orbit handling are listed in the same file.
- Network accuracy is measured on Sen1Floods11 held-out countries (single seed, 125 chips); the event maps use SAR thresholding.
- NDVI is absent at the flood dates because of monsoon cloud, which is why the Sentinel-1 VH series is built alongside it.

## Containers

```powershell
docker build --target api -t agriflood-api .       # FastAPI + dashboard
docker build --target worker -t agriflood-worker . # batch jobs (flood mapping, inference)
```

## Run the API and dashboard

```powershell
uv run uvicorn agriflood.api.app:create_app --factory --port 8080     # dashboard at http://localhost:8080/
```
