"""Phase 7: SAR flood map and district / sub-district impact for one event.

Usage: uv run python scripts/map_flood.py <event> [--method otsu]
Needs aligned S1 groups (align_s1.py) and static layers (build_layers.py static).
Outputs: data/interim/results/<event>/<method>/{classes,score,indicators}.tif, polygons.gpkg
         data/catalog/<event>_impact_<method>.json
Idempotent: existing rasters are reused (delete the folder to recompute).
"""

import json
import sys
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
import yaml
from odc.geo.geobox import GeoBox
from rasterio.windows import Window

from agriflood.analytics.zonal import indicator_bands, zonal_impact
from agriflood.baselines.otsu import chip_threshold, despeckle_db
from agriflood.core.config import load_events
from agriflood.core.preprocess_config import load_preprocess
from agriflood.core.scratch import configure_scratch
from agriflood.data.boundaries import event_aoi, load_boundaries
from agriflood.data.cog import assert_cog
from agriflood.inference.flood import classify, water_score
from agriflood.inference.sar_water import crop_halo, read_halo, sample_db
from agriflood.inference.vectorise import flood_polygons
from agriflood.preprocess.align import event_geobox, to_crs, write_cog_windows

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data" / "catalog"
BOUNDS = ROOT / "data" / "raw" / "boundaries"


def fallback_threshold() -> float:
    """VV threshold learned on Sen1Floods11 train chips (GRD sigma0: a domain gap for RTC)."""
    path = CATALOG / "baselines_sen1floods11.json"
    if path.exists():
        return float(json.loads(path.read_text("utf-8"))["global_thresholds_db"]["vv_db"])
    return -15.0


def main(event: str, method: str) -> None:
    configure_scratch()
    pre = load_preprocess()
    base_cfg = yaml.safe_load((ROOT / "config" / "baselines.yaml").read_text("utf-8"))["otsu"]
    ev = load_events().events[event]
    adm2 = load_boundaries(BOUNDS / "IND-ADM2_simplified.geojson")
    _, districts = event_aoi(ev, adm2)
    assert districts is not None
    crs = pre.grid.crs[event]
    union = districts.geometry.union_all()
    geobox: GeoBox = event_geobox(union, crs, pre.grid.resolution_m)
    mask = to_crs(union, "EPSG:4326", crs)
    aligned = ROOT / "data" / "interim" / "aligned" / event
    out_dir = ROOT / "data" / "interim" / "results" / event / method

    cat = json.loads((CATALOG / f"{event}_aligned_s1.json").read_text("utf-8"))
    groups = [g for g in cat["groups"] if "cog" in g]
    scenes: dict[str, list[tuple[Path, float]]] = {"pre": [], "flood": []}
    thresholds: dict[str, Any] = {}
    fallback = fallback_threshold()
    lee = pre.s1.speckle.size if pre.s1.speckle.method == "lee" else 0
    for g in groups:
        path = aligned / g["cog"]["path"]
        with rasterio.open(path) as ds:
            assert ds.transform == geobox.affine and ds.shape == (geobox.height, geobox.width), (
                f"{path.name} is not on the event grid"
            )
        sample = sample_db(path)
        t, used = chip_threshold(sample, tuple(base_cfg["vv_bounds_db"]), fallback)
        thresholds[path.name] = {"vv_db": round(t, 2), "otsu": used, "phase": g["phase"]}
        scenes[g["phase"]].append((path, t))
        print(f"{path.name}: threshold {t:.2f} dB ({'otsu' if used else 'fallback'})", flush=True)
    assert scenes["flood"], "no flood-date scene aligned"

    halo = lee // 2 if lee else 0

    def layer(name: str, w: Window) -> np.ndarray:
        with rasterio.open(aligned / f"{name}.tif") as ds:
            return ds.read(1, window=w)

    def vv(path: Path, w: Window) -> np.ndarray:
        return crop_halo(despeckle_db(read_halo(path, w, halo), lee, pre.s1.speckle.enl), halo)

    def read_classes(w: Window) -> np.ndarray:
        flood = [(vv(p, w), t) for p, t in scenes["flood"]]
        before = [(vv(p, w), t) for p, t in scenes["pre"]]
        return classify(
            [v < t for v, t in flood], [np.isfinite(v) for v, _ in flood],
            [v < t for v, t in before], layer("permanent_water", w) == 1,
            layer("slope_flag", w) == 1,
        )[None]  # fmt: skip

    def read_score(w: Window) -> np.ndarray:
        best = np.full((int(w.height), int(w.width)), -1.0, np.float32)
        for p, t in scenes["flood"]:
            v = vv(p, w)
            best = np.where(np.isfinite(v), np.maximum(best, water_score(v, t)), best)
        return np.where(best >= 0, np.round(best * 100), 255).astype(np.uint8)[None]

    common: dict[str, Any] = {"mask_geom": mask, "window": pre.compute.chunk_px}
    classes, score = out_dir / "classes.tif", out_dir / "score.tif"
    if not classes.exists():
        write_cog_windows(read_classes, geobox, classes, bands=1, dtype="uint8", nodata=255,
                          kind="categorical", **common)  # fmt: skip
    print("classes done", flush=True)
    if not score.exists():
        write_cog_windows(read_score, geobox, score, bands=1, dtype="uint8", nodata=255,
                          kind="continuous", **common)  # fmt: skip
    print("score done", flush=True)
    ind = out_dir / "indicators.tif"
    if not ind.exists():

        def read_ind(w: Window) -> np.ndarray:
            with rasterio.open(classes) as ds:
                c = ds.read(1, window=w)
            return indicator_bands(c, layer("worldcover", w))

        write_cog_windows(read_ind, geobox, ind, bands=4, dtype="uint8", nodata=0,
                          kind="categorical", **common)  # fmt: skip
    for p in (classes, score, ind):
        assert_cog(p)

    adm3 = load_boundaries(BOUNDS / "IND-ADM3_simplified.geojson")
    subs = adm3[adm3.geometry.representative_point().within(union)]
    impact: dict[str, Any] = {}
    for level, gdf in (("ADM2", districts), ("ADM3", subs)):
        regions = gdf.rename(columns={"shapeID": "shape_id", "shapeName": "name"})
        impact[level] = zonal_impact(ind, gpd.GeoDataFrame(regions, crs=adm2.crs))
        print(f"{level}: {len(impact[level])} regions", flush=True)

    polys = list(flood_polygons(classes))
    if polys:
        gpd.GeoDataFrame(
            {"area_ha": [a / 10_000 for _, a in polys]}, geometry=[g for g, _ in polys], crs=crs
        ).to_crs("EPSG:4326").to_file(out_dir / "polygons.gpkg", driver="GPKG")
    print(f"{len(polys)} flood polygons", flush=True)
    (CATALOG / f"{event}_impact_{method}.json").write_text(
        json.dumps({
            "event": event, "method": method, "thresholds": thresholds,
            "scenes": {k: [p.name for p, _ in v] for k, v in scenes.items()},
            "impact": impact,
        }, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )  # fmt: skip
    totals = {k: round(sum(r[k] for r in impact["ADM2"])) for k in (
        "region_ha", "observed_ha", "flooded_ha", "flooded_cropland_ha")}  # fmt: skip
    print("ADM2 totals (ha):", totals)


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0], args[args.index("--method") + 1] if "--method" in args else "otsu")
