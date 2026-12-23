# Architecture

```
Planetary Computer STAC ──> catalog (item IDs in git)
        │
        ├─ Sentinel-1 RTC ──> align (UTM 10 m, int16 dB) ──┐
        ├─ Sentinel-2 L2A ──> cloud mask, indices (20 m) ──┤
        ├─ WorldCover, JRC, DEM ──> static layers ─────────┤
        └─ kharif series ──> 10-day composites, phenology  │
                                                           v
                     flood classes (Otsu or U-Net, tiled with blending)
                                                           │
                        zonal statistics per district / sub-district
                                                           │
        COGs in MinIO ──> TiTiler          PostGIS <──> FastAPI ──> MapLibre
                                              ^
                                              └── GIS agent (read-only tools)
```

## Properties the pipeline relies on

- Every raster step reads and writes by window, so memory does not grow with the area.
- Outputs are written atomically and skipped when present, so jobs can be restarted.
- Areas are computed on a projected grid; unobserved pixels are never counted as dry.
- Results are keyed by (event, method); reloading replaces them in one transaction.

## Scaling to all of India (design, not implemented)

| Concern | Design |
| --- | --- |
| Partitioning | One job per MGRS tile and date range; outputs keyed by tile and STAC item IDs |
| Compute | Containerised workers on a queue (Argo Workflows or Airflow); GPU pool for inference only |
| Data locality | Run next to the imagery (Planetary Computer is in Azure West Europe) instead of downloading |
| Storage | COGs in object storage with lifecycle rules; a STAC catalogue of our own outputs |
| Spatial joins | PostGIS partitioned by event and state; Apache Sedona on Spark when polygon-to-boundary joins outgrow one node |
| Zonal statistics | Per tile, then summed per region; sums are additive, percentages are recomputed from sums |
| Boundaries | Versioned by snapshot: districts are redrawn (Andhra Pradesh, 2022) |
| Monitoring | Per-scene backscatter statistics against the training distribution, flood fraction bounds, job failures |

## Deployment mapping (not deployed: no cloud account was used)

| Here | AWS | GCP | Azure |
| --- | --- | --- | --- |
| API container | ECS or App Runner | Cloud Run | Container Apps |
| MinIO | S3 | Cloud Storage | Blob Storage |
| PostGIS | RDS for PostgreSQL | Cloud SQL | Database for PostgreSQL |
| Batch workers | AWS Batch | Cloud Batch | Azure Batch |

The repository does not include authentication, TLS or infrastructure-as-code; those are prerequisites for a
public deployment.
