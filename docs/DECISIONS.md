# Decisions (ADR-style, concise)

## D001 Repository root
- Options: nested repo inside the parent working folder, or a standalone repo.
- Choice: standalone repo at `AgriFlood_SAR/`.
- Consequence: commits and hooks affect only this project.

## D002 PyTorch build
- Options: CPU build, or the CUDA build matching the driver.
- Choice: CUDA 13.2 wheels (`cu132`) on Windows, CPU wheels on Linux CI, selected by platform markers in `pyproject.toml`.
- Consequence: GPU tests are marked `gpu` and skipped when CUDA is absent.

## D003 Package layout
- Choice: one `agriflood` package with `[tool.uv.workspace]` declared so members can be added later.

## D004 Local GPU budget
- Facts: GTX 1650, 4 GB VRAM.
- Choice: U-Net training uses mixed precision (AMP) with batch size 4-8. Prithvi-EO-2.0 fine-tuning will likely need its smallest variant, or a Kaggle/Colab GPU.
- Consequence: heavy runs not done locally are labelled as such in results.

## D005 Light Docker stack
- Choice: exactly four containers (PostGIS, MinIO, TiTiler, MLflow); no additional services.
- Consequence: MLflow uses a SQLite backend in a volume and one worker. Host Postgres port is 5433 to avoid clashing with other local stacks.

## D006 MinIO image source
- Problem: the official `minio/minio` images are no longer pullable from Docker Hub or quay.io.
- Choice: Chainguard's MinIO build, pinned by digest (`@sha256:2ef0154c...`, RELEASE.2026-12-14) because only `latest` exists as a tag.
- Consequence: reproducible; upgrading means deliberately bumping the digest.

## D007 AOI definition
- Options: hand-drawn bounding boxes, or named districts.
- Choice: each event lists geoBoundaries ADM2 districts (2021 snapshot); the bbox is derived (+0.05 degrees) and rasters are masked to the district polygons.
- Consequence: the AOI ties to the district KPI. 2021 boundaries predate the April 2022 Andhra Pradesh reorganisation, so new districts (Konaseema, Alluri Sitharama Raju, Eluru) are contained in, or partly outside, the older polygons. The Assam AOI covers Brahmaputra-valley districts only.

## D008 Boundary resolution
- Choice: simplified geoBoundaries geometry for AOI selection and PostGIS for now (735 of 736 ADM2, 6,820 of 6,836 ADM3 units).
- Consequence: Phase 7 zonal statistics must reload full-resolution boundaries.

## D009 Large-raster processing
- Problem: `rasterio.merge` reads whole source tiles and exhausted memory on a 32 GB machine with limited commit headroom.
- Choice: own windowed mosaic (2048 px windows), per-window polygon mask, block-wise COG translate; a unit test bounds peak memory.
- Consequence: memory is independent of AOI size; tiles must share a pixel grid (checked).

## D010 Data provenance
- Choice: commit STAC item IDs, boundary snapshot URLs and hashes, and the Sen1Floods11 manifest under `data/catalog/`; raw data and COGs stay out of git.
