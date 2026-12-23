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

## D011 Alignment and storage
- Choice: odc-stac onto one UTM 10 m grid per event; S1 stored unfiltered as int16 dB (0.01 dB), speckle filtering applied at use time; Sentinel-2 layers on 20 m.
- Consequence: the filter is a config choice without reprocessing; optical products are coarser than SAR.

## D012 Which scenes are processed
- Problem: a bounding-box STAC search returns scenes that barely touch the districts.
- Choice: compute footprint coverage of the district polygons; process only the same-orbit pre/flood pairs and high-coverage flood passes listed in `config/preprocess.yaml`.
- Consequence: parts of an AOI can be unobserved on a date; results report the observed fraction and never count unobserved land as dry.

## D013 Remote reads
- Choice: HTTP timeouts, retries, freshly signed URLs per window, atomic writes (`.part` then rename).
- Consequence: long jobs fail loudly instead of hanging; a restart redoes only unfinished files.

## D014 Model split
- Choice: hold out whole countries (India, Sri Lanka, Bolivia) for test, Ghana for validation.
- Alternative: the official chip-level split, kept only for the classical baselines so they can be compared with published work.

## D015 API jobs
- Choice: `POST /analyses` computes impact inside a user polygon over an already processed flood map. It does not fetch new imagery.
- Consequence: seconds instead of hours, and dates outside the processed window are rejected.

## D016 Agent data access
- Choice: typed tools over parameterised SQL with a read-only database login; no text-to-SQL; new jobs need confirmation.

## D017 Time series resolution
- Choice: 100 m composites from COG overviews, 10-day periods.
- Consequence: feasible over whole AOIs on one machine; small fields are mixed pixels.

## D018 Dependency groups
- Choice: ML packages in a default `ml` group so the API image can be built without them.

## D019 Training precision (supersedes the AMP part of D004)
- Problem: fp16 autocast produced all-NaN output with cuDNN on this GTX 1650 (also with random weights; fine with cuDNN off).
- Choice: train in fp32; loss computed in fp32. fp32 at batch 8 and 256 px peaks at 929 MB, so AMP is not needed here.
- Consequence: `train.amp: false`; enable AMP on other GPUs only after a NaN check.

## D020 COG translation
- Problem: rio-cogeo `cog_translate` stalled for over 2.5 hours at 100% CPU on a 4-band 32,119 x 28,507 raster.
- Choice: GDAL's COG driver through `rasterio.shutil.copy` (10 s on the same file); rio-cogeo kept for validation only.
- Consequence: cause of the stall is unproven; the writer keeps the `.part` then rename pattern.

## D021 Coverage gate for district numbers
- Choice: every district area carries its observed share; below `min_observed_pct` (80, `config/gee.yaml`) a district is reported as "partially observed", never as low flooding.
- Consequence: East Godavari (4.9%) and West Godavari (65%) are flagged for the Godavari pair.

## D022 Validation against reports uses opened, dated, state-wide figures only
- Problem: district-wise crop-loss tables for the two events could not be opened (ASDMA and NRSC links failed); a search hit with a district table was an October 2020 article.
- Choice: compare only with documents that were downloaded and read, recording URL, document date and an `opened` flag (`data/catalog/reported_figures.json`). Compare totals, not district ranks.
- Consequence: no rank correlation was computed. Ratios against state totals are 1.72x (Assam, six districts) and 3.40x (Andhra Pradesh, East and West Godavari); causes are not tested.

## D023 Drift and sanity thresholds are defaults, not tuned
- Choice: flag a scene when its VV median moves more than 3 dB from the training reference or its p5-p95 spread changes by more than 50 %; flood fraction bounds 0 to 0.6.
- Consequence: the thresholds have not been calibrated against known failures, so a flag means "review", and a missing flag is not proof that a scene is fine. One of four event scenes is flagged.

## D024 Model registry is local
- Choice: register the late-fusion U-Net in the MLflow registry backed by the local sqlite store (`mlruns/mlflow.db`, git-ignored), with input signature and the model card attached.
- Consequence: the registry is not the Docker MLflow server and has no stage promotion or approval workflow; it is reproducible from the checkpoint with `scripts/register_model.py`.
