"""Common-grid layers for an event (static rasters, Sentinel-2 composites, chip manifest).

Usage: uv run python scripts/build_layers.py <event> <static|s2|chips> [...]
Outputs in data/interim/aligned/<event>/ (git-ignored); records in data/catalog/ (committed).
Idempotent: existing outputs are skipped.
"""

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import odc.stac
import planetary_computer as pc
import rasterio
from dotenv import load_dotenv
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.windows import Window
from shapely.geometry import shape
from shapely.ops import unary_union

from agriflood.core.config import load_events
from agriflood.core.preprocess_config import PreprocessConfig, load_preprocess
from agriflood.core.scratch import configure_scratch, scratch_dir
from agriflood.data.ancillary import find_items, signed_hrefs
from agriflood.data.boundaries import event_aoi, load_boundaries
from agriflood.data.cog import assert_cog, cog_summary
from agriflood.data.stac import STAC_API
from agriflood.preprocess.align import event_geobox, slices, to_crs, write_cog_windows
from agriflood.preprocess.layers import (
    INDEX_NODATA,
    chip_windows,
    index_composite,
    permanent_water,
    slope_degrees,
    warped_reader,
)
from agriflood.preprocess.s2 import baseline_offset

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data" / "catalog"


def context(event: str, resolution: float) -> tuple[Any, Any, tuple[float, ...]]:
    ev = load_events().events[event]
    gdf = load_boundaries(ROOT / "data" / "raw" / "boundaries" / "IND-ADM2_simplified.geojson")
    bbox, sel = event_aoi(ev, gdf)
    assert sel is not None, "event must be defined by districts"
    crs = load_preprocess().grid.crs[event]
    union = sel.geometry.union_all()
    return event_geobox(union, crs, resolution), to_crs(union, "EPSG:4326", crs), tuple(bbox)


def progress(t0: float) -> Any:
    def report(n: int, total: int, done: int) -> None:
        print(f"    window {n}/{total} (computed {done}) t={time.time() - t0:.0f}s", flush=True)

    return report


def record(event: str, name: str, payload: dict[str, Any]) -> None:
    path = CATALOG / f"{event}_layers.json"
    data = json.loads(path.read_text("utf-8")) if path.exists() else {"event": event, "layers": {}}
    data["layers"][name] = payload
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def static(event: str, pre: PreprocessConfig) -> None:
    geobox, mask, bbox = context(event, pre.grid.resolution_m)
    out_dir = ROOT / "data" / "interim" / "aligned" / event
    cogs = ROOT / "data" / "interim" / "cogs" / event

    wc = out_dir / "worldcover.tif"
    if not wc.exists():
        read = warped_reader(
            [cogs / "worldcover_2021.tif"], geobox, resampling=Resampling.nearest,
            fill=0, dtype="uint8",
        )  # fmt: skip
        write_cog_windows(
            read, geobox, wc, bands=1, dtype="uint8", nodata=0, kind="categorical",
            mask_geom=mask, window=pre.compute.chunk_px,
        )  # fmt: skip
    assert_cog(wc)
    record(event, "worldcover", {"cog": cog_summary(wc), "source": "worldcover_2021.tif"})
    print(event, "worldcover done", flush=True)

    perm = out_dir / "permanent_water.tif"
    if not perm.exists():
        occ = warped_reader(
            [cogs / "jrc_gsw_occurrence.tif"], geobox, resampling=Resampling.nearest,
            fill=255, dtype="uint8",
        )  # fmt: skip
        write_cog_windows(
            lambda w: permanent_water(occ(w), pre.jrc.permanent_occurrence_pct), geobox, perm,
            bands=1, dtype="uint8", nodata=255, kind="categorical", mask_geom=mask,
            window=pre.compute.chunk_px,
        )  # fmt: skip
    assert_cog(perm)
    record(event, "permanent_water", {
        "cog": cog_summary(perm), "occurrence_pct": pre.jrc.permanent_occurrence_pct,
    })  # fmt: skip
    print(event, "permanent water done", flush=True)

    slope = out_dir / "slope_flag.tif"
    items = find_items(pre.dem.collection, bbox)
    if not slope.exists():
        # Slope on the DEM's ~30 m resolution (upsampling first would create stair artefacts).
        gb30, _, _ = context(event, 30)
        read = warped_reader(
            [f"/vsicurl/{h}" for h in signed_hrefs(items, "data", pc.sign)], gb30,
            resampling=Resampling.bilinear, fill=np.nan, dtype="float32",
        )  # fmt: skip
        dem = read(Window(0, 0, gb30.width, gb30.height))[0]
        deg = slope_degrees(dem, 30.0)
        flag = np.where(np.isfinite(deg), deg > pre.dem.slope_flag_deg, 255).astype(np.uint8)
        del dem, deg
        tmp = scratch_dir() / f"slope30_{event}.tif"
        with rasterio.open(
            tmp, "w", driver="GTiff", width=gb30.width, height=gb30.height, count=1,
            dtype="uint8", crs=str(gb30.crs), transform=gb30.affine, nodata=255,
            tiled=True, compress="deflate",
        ) as dst:  # fmt: skip
            dst.write(flag, 1)
        del flag
        up = warped_reader([tmp], geobox, resampling=Resampling.nearest, fill=255, dtype="uint8")
        write_cog_windows(
            up, geobox, slope, bands=1, dtype="uint8", nodata=255, kind="categorical",
            mask_geom=mask, window=pre.compute.chunk_px,
        )  # fmt: skip
        tmp.unlink()
    assert_cog(slope)
    record(event, "slope_flag", {
        "cog": cog_summary(slope), "slope_flag_deg": pre.dem.slope_flag_deg,
        "items": [i.id for i in items],
    })  # fmt: skip
    print(event, "slope done", flush=True)


def s2(event: str, pre: PreprocessConfig) -> None:
    res = pre.s2.resolution_m
    geobox, mask, _ = context(event, res)
    out_dir = ROOT / "data" / "interim" / "aligned" / event
    cat = json.loads((CATALOG / f"{event}.json").read_text("utf-8"))
    client = Client.open(STAC_API)
    for name, dates in pre.s2.composites[event].items():
        out = out_dir / f"s2_{name}.tif"
        recs = [r for r in cat["searches"]["s2_kharif"]["items"] if r["datetime"][:10] in dates]
        ids = sorted(r["id"] for r in recs)
        items = list(client.search(collections=["sentinel-2-l2a"], ids=ids).items())
        assert len(items) == len(ids) > 0, f"{name}: STAC returned {len(items)} of {len(ids)}"
        offset_of = {
            r["datetime"][:10]: baseline_offset(
                r["s2:processing_baseline"], pre.s2.boa_offset, pre.s2.boa_offset_baseline
            )
            for r in recs
        }
        feet = [to_crs(shape(i.geometry), "EPSG:4326", geobox.crs.to_string()) for i in items]
        t0 = time.time()

        def read(w: Window, items: list[Any] = items, offset_of: dict[str, int] = offset_of) -> Any:
            rs, cs = slices(w)
            sub = geobox[rs, cs]
            for attempt in range(4):
                try:
                    ds = odc.stac.load(
                        [pc.sign(i) for i in items], bands=["B03", "B04", "B08", "B11", "SCL"],
                        geobox=sub, chunks={"x": 512, "y": 512}, groupby="solar_day",
                        resampling={"SCL": "nearest", "*": "bilinear"},
                    ).compute(scheduler="threads", num_workers=pre.compute.io_workers)  # fmt: skip
                    break
                except (OSError, rasterio.errors.RasterioError) as exc:
                    if attempt == 3:
                        raise
                    print(f"    retry after {type(exc).__name__}: {exc}", flush=True)
                    time.sleep(10 * (attempt + 1))
            days = [str(t)[:10] for t in ds.time.values]
            stack = {b: np.asarray(ds[b].values) for b in ds.data_vars}
            return index_composite(
                {str(k): v for k, v in stack.items()}, offsets=[offset_of[d] for d in days],
                scl_classes=pre.s2.scl_mask_classes,
                dilate_px=max(1, pre.s2.mask_dilate_px * 10 // res),
            )  # fmt: skip

        if not out.exists():
            write_cog_windows(
                read, geobox, out, bands=2, dtype="int16", nodata=INDEX_NODATA, kind="continuous",
                mask_geom=mask, valid_geom=unary_union(feet), window=1024,
                descriptions=("ndvi_x10000", "mndwi_x10000"), progress=progress(t0),
            )  # fmt: skip
        assert_cog(out)
        record(event, f"s2_{name}", {"cog": cog_summary(out), "dates": dates, "items": ids})
        print(f"{event} s2_{name} done in {time.time() - t0:.0f}s", flush=True)


def chips(event: str, pre: PreprocessConfig) -> None:
    out_dir = ROOT / "data" / "interim" / "aligned" / event
    cat = json.loads((CATALOG / f"{event}_aligned_s1.json").read_text("utf-8"))
    size = pre.chips.size
    manifest: dict[str, Any] = {"event": event, "size": size, "scenes": {}}
    for g in cat["groups"]:
        if "cog" not in g:
            continue
        name = g["cog"]["path"]
        with rasterio.open(out_dir / name) as ds:
            strips = []
            for row in range(0, ds.height - size + 1, size):
                vv = ds.read(1, window=Window(0, row, ds.width, size))
                for c in chip_windows(vv != ds.nodata, size, pre.chips.min_valid_frac):
                    strips.append({**c, "row": row})
        manifest["scenes"][name] = {"phase": g["phase"], "n_chips": len(strips), "chips": strips}
        print(event, name, len(strips), "chips", flush=True)
    (CATALOG / f"{event}_chips.json").write_text(
        json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    configure_scratch()
    odc.stac.configure_rio(cloud_defaults=True)
    event, steps = sys.argv[1], sys.argv[2:]
    for step in steps:
        {"static": static, "s2": s2, "chips": chips}[step](event, load_preprocess())
