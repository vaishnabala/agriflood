"""Phase 6: kharif NDVI and VH time series on cropland, phenology and flood damage flags.

Usage: uv run python scripts/build_timeseries.py <event>
Needs flood classes from map_flood.py for the damage flag. Resumable: each 10-day composite
is checkpointed. Outputs data/interim/results/<event>/timeseries/ and
data/catalog/<event>_timeseries.json.
"""

import datetime as dt
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import odc.stac
import planetary_computer as pc
import rasterio
import yaml
from dotenv import load_dotenv
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.vrt import WarpedVRT

from agriflood.core.config import load_events
from agriflood.core.preprocess_config import load_preprocess
from agriflood.core.scratch import configure_scratch
from agriflood.data.boundaries import event_aoi, load_boundaries
from agriflood.data.stac import STAC_API
from agriflood.preprocess.align import event_geobox, to_crs, write_cog_windows
from agriflood.preprocess.remote import configure_http, with_retries
from agriflood.preprocess.s2 import baseline_offset, cloud_mask, ndvi, reflectance
from agriflood.timeseries.series import (
    change_around,
    damage_flag,
    fill_gaps,
    phenology,
    smooth,
)

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data" / "catalog"
S1_ORBIT = {"godavari_2022": 92, "assam_2022": 41}  # one orbit: constant viewing geometry


def warp(path: Path, geobox: Any, how: Resampling, dtype: str, band: int = 1) -> np.ndarray:
    with (
        rasterio.open(path) as src,
        WarpedVRT(
            src, crs=str(geobox.crs), transform=geobox.affine, width=geobox.width,
            height=geobox.height, resampling=how, dtype=dtype,
        ) as vrt,
    ):  # fmt: skip
        out: np.ndarray = vrt.read(band)
    return out


def main(event: str) -> None:
    load_dotenv(ROOT / ".env")
    configure_scratch()
    configure_http()
    cfg = yaml.safe_load((ROOT / "config" / "timeseries.yaml").read_text("utf-8"))
    pre = load_preprocess()
    gdf = load_boundaries(ROOT / "data" / "raw" / "boundaries" / "IND-ADM2_simplified.geojson")
    ev = load_events().events[event]
    _, districts = event_aoi(ev, gdf)
    assert districts is not None
    crs = pre.grid.crs[event]
    res = cfg["resolution_m"]
    union = districts.geometry.union_all()
    geobox = event_geobox(union, crs, res)
    out_dir = ROOT / "data" / "interim" / "results" / event / "timeseries"
    ck_dir = out_dir / "periods"
    ck_dir.mkdir(parents=True, exist_ok=True)

    aligned = ROOT / "data" / "interim" / "aligned" / event
    cover = warp(aligned / "worldcover.tif", geobox, Resampling.mode, "uint8")
    names = list(districts["shapeName"])
    zones = rasterize(
        [(to_crs(g, "EPSG:4326", crs), i + 1) for i, g in enumerate(districts.geometry)],
        out_shape=(geobox.height, geobox.width), transform=geobox.affine, dtype="uint8",
    )  # fmt: skip
    crop = (cover == 40) & (zones > 0)
    zone = zones[crop]
    print(f"{event}: {int(crop.sum())} cropland pixels at {res} m", flush=True)

    start, end = dt.date.fromisoformat(cfg["start"]), dt.date.fromisoformat(cfg["end"])
    days = cfg["period_days"]
    n_periods = (end - start).days // days + 1
    cat = json.loads((CATALOG / f"{event}.json").read_text("utf-8"))["searches"]
    baseline_of = {
        r["datetime"][:10]: r["s2:processing_baseline"] for r in cat["s2_kharif"]["items"]
    }
    client = Client.open(STAC_API)

    def items_between(key: str, collection: str, a: dt.date, b: dt.date) -> list[Any]:
        ids = [
            r["id"] for r in cat[key]["items"]
            if a <= dt.date.fromisoformat(r["datetime"][:10]) <= b
            and (collection != "sentinel-1-rtc" or r["sat:relative_orbit"] == S1_ORBIT[event])
        ]  # fmt: skip
        return list(client.search(collections=[collection], ids=ids).items()) if ids else []

    def load(items: list[Any], bands: list[str], resampling: Any) -> Any:
        return with_retries(
            lambda: odc.stac.load(
                [pc.sign(i) for i in items], bands=bands, geobox=geobox, groupby="solar_day",
                chunks={"x": 1024, "y": 1024}, resampling=resampling,
            ).compute(scheduler="threads", num_workers=pre.compute.io_workers)
        )  # fmt: skip

    t0 = time.time()
    for p in range(n_periods):
        ck = ck_dir / f"p{p:02d}.npz"
        if ck.exists():
            continue
        a = start + dt.timedelta(days=p * days)
        b = min(end, a + dt.timedelta(days=days - 1))
        best = np.full(int(crop.sum()), np.nan, np.float32)  # max NDVI of the period
        items = items_between("s2_kharif", "sentinel-2-l2a", a, b)
        if items:
            ds = load(items, ["B04", "B08", "SCL"], {"SCL": "nearest", "*": "bilinear"})
            for i, stamp in enumerate(ds.time.values):
                offset = baseline_offset(
                    baseline_of[str(stamp)[:10]], pre.s2.boa_offset, pre.s2.boa_offset_baseline
                )
                red = ds["B04"].values[i][crop]
                v = ndvi(reflectance(ds["B08"].values[i][crop], offset), reflectance(red, offset))
                scl = ds["SCL"].values[i]
                v[cloud_mask(scl, pre.s2.scl_mask_classes, 1)[crop] | (red == 0)] = np.nan
                best = np.fmax(best, v)
        vh = np.full(best.shape, np.nan, np.float32)
        items = items_between("s1_kharif", "sentinel-1-rtc", a, b)
        if items:
            ds = load(items, ["vh"], "average")
            stack = ds["vh"].values[:, crop]
            stack = np.where(stack > 0, stack, np.nan)
            seen = np.isfinite(stack).any(axis=0)
            vh[seen] = 10 * np.log10(np.nanmedian(stack[:, seen], axis=0))
        np.savez_compressed(ck.with_suffix(".tmp.npz"), ndvi=best, vh=vh)
        ck.with_suffix(".tmp.npz").replace(ck)
        print(
            f"  period {p + 1}/{n_periods} {a}..{b}: NDVI seen {np.isfinite(best).mean():.0%}, "
            f"VH seen {np.isfinite(vh).mean():.0%} t={time.time() - t0:.0f}s",
            flush=True,
        )

    stacks = [np.load(ck_dir / f"p{p:02d}.npz") for p in range(n_periods)]
    raw = np.stack([s["ndvi"] for s in stacks])
    vh_db = np.stack([s["vh"] for s in stacks])
    ndvi_s = smooth(
        fill_gaps(raw, cfg["max_gap_periods"]), cfg["savgol"]["window"], cfg["savgol"]["polyorder"]
    )
    pheno = phenology(ndvi_s, **cfg["phenology"])

    flood_period = (ev.flood[0] - start).days // days
    window = cfg["change"]["window_periods"]
    ndvi_change = change_around(fill_gaps(raw, cfg["max_gap_periods"]), flood_period, window)
    vh_change = change_around(vh_db, flood_period, window)

    classes = ROOT / "data" / "interim" / "results" / event / "otsu" / "classes.tif"
    flooded = np.zeros(int(crop.sum()), bool)
    if classes.exists():
        is_flood = rasterio.open(classes).read(1) == 1
        tmp = out_dir / "flood01.tif"
        with rasterio.open(classes) as src:
            profile = {**src.profile, "driver": "GTiff", "nodata": None}
        with rasterio.open(tmp, "w", **profile) as dst:
            dst.write(is_flood.astype(np.uint8), 1)
        del is_flood
        fraction = warp(tmp, geobox, Resampling.average, "float32")
        flooded = fraction[crop] >= 0.3
        tmp.unlink()
    flags = damage_flag(flooded, ndvi_change, cfg["change"]["ndvi_drop"])

    def save(name: str, values: np.ndarray, dtype: str, nodata: float) -> None:
        full = np.full((1, geobox.height, geobox.width), nodata, dtype)
        full[0][crop] = np.where(np.isfinite(values), values, nodata)
        write_cog_windows(
            lambda w: full[:, w.row_off : w.row_off + w.height, w.col_off : w.col_off + w.width],
            geobox, out_dir / f"{name}.tif", bands=1, dtype=dtype, nodata=nodata,
            kind="categorical", window=2048,
        )  # fmt: skip

    save("sos_period", pheno["start"], "int16", -32768)
    save("peak_period", pheno["peak"], "int16", -32768)
    save("season_length", pheno["length"], "int16", -32768)
    save("ndvi_change", np.round(ndvi_change * 10000), "int16", -32768)
    save("damage", flags, "uint8", 254)

    def mean(x: np.ndarray) -> float | None:
        v = x[np.isfinite(x)]
        return round(float(v.mean()), 4) if v.size else None

    summary: dict[str, Any] = {}
    for i, name in enumerate(names, start=1):
        m = zone == i
        sel = m & (pheno["start"] >= 0)
        summary[name] = {
            "cropland_px": int(m.sum()),
            "ndvi_observed": [mean(raw[p][m]) for p in range(n_periods)],
            "ndvi_smoothed": [mean(ndvi_s[p][m]) for p in range(n_periods)],
            "vh_db": [mean(vh_db[p][m]) for p in range(n_periods)],
            "median_start_period": float(np.median(pheno["start"][sel])) if sel.any() else None,
            "median_peak_period": float(np.median(pheno["peak"][sel])) if sel.any() else None,
            "mean_vh_change_db_flooded": mean(vh_change[m & flooded]),
            "mean_ndvi_change_flooded": mean(ndvi_change[m & flooded]),
            "mean_ndvi_change_unflooded": mean(ndvi_change[m & ~flooded]),
            "flooded_px": int((m & flooded).sum()),
            "damaged_px": int((flags[m] == 1).sum()),
            "unknown_px": int((flags[m] == 255).sum()),
        }
    both = np.isfinite(raw) & np.isfinite(vh_db)
    corr = float(np.corrcoef(raw[both], vh_db[both])[0, 1]) if both.sum() > 100 else None
    (CATALOG / f"{event}_timeseries.json").write_text(
        json.dumps({
            "event": event, "resolution_m": res, "period_days": days, "config": cfg,
            "periods": [str(start + dt.timedelta(days=p * days)) for p in range(n_periods)],
            "ndvi_observed_frac": [round(float(np.isfinite(r).mean()), 4) for r in raw],
            "s1_orbit": S1_ORBIT[event], "ndvi_vh_correlation": corr,
            "flood_period": flood_period, "districts": summary,
        }, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )  # fmt: skip
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
