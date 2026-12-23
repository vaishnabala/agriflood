"""Agreement between the Earth Engine and the local flood maps (NOT accuracy: neither is truth).

Both are put on the local 100 m grid (local classes.tif reduced by mode; EE image downloaded on the
same grid). Only pixels valid in BOTH pipelines are compared: local observed (class != 255) and EE
valid in both pre and flood mosaics. Also reports flooded hectares per district from each pipeline
on that same common footprint.

Usage: uv run python scripts/compare_gee_local.py godavari_2022
Writes data/catalog/<event>_gee_vs_local.json
"""

import io
import json
import os
import sys
import zipfile
from pathlib import Path

import ee
import rasterio
import requests
from dotenv import load_dotenv
from rasterio.enums import Resampling
from rasterio.features import rasterize
from shapely.geometry import mapping

from agriflood.core.config import load_events
from agriflood.data.boundaries import event_aoi, load_boundaries
from agriflood.gee import flood as gf

ROOT = Path(__file__).resolve().parents[1]
STEP = 10  # 10 m -> 100 m


def main(event: str) -> None:
    load_dotenv(ROOT / ".env")
    ee.Initialize(project=os.environ["EE_PROJECT"])
    ev = load_events().events[event]
    gdf = load_boundaries(ROOT / "data" / "raw" / "boundaries" / "IND-ADM2_simplified.geojson")
    _, sel = event_aoi(ev, gdf)
    assert sel is not None
    classes = ROOT / "data" / "interim" / "results" / event / "otsu" / "classes.tif"
    with rasterio.open(classes) as ds:
        h, w = ds.height // STEP, ds.width // STEP
        local = ds.read(1, out_shape=(h, w), resampling=Resampling.mode)
        tr = ds.transform * ds.transform.scale(STEP, STEP)
        crs = ds.crs
    aoi = ee.Geometry(mapping(sel.union_all()))
    before, during = (
        gf.speckle(ee, gf.s1_mosaic(ee, aoi, (str(a), str(b)))) for a, b in (ev.pre_flood, ev.flood)
    )
    thr = json.loads((ROOT / "data" / "catalog" / f"{event}_gee.json").read_text())["threshold_db"]
    flood = gf.flood_image(ee, before, during, thr, gf.permanent_water(ee))
    valid = before.select("VV").mask().And(during.select("VV").mask())
    img = ee.Image.cat([flood.unmask(0), valid.unmask(0).rename("valid")]).toByte()
    url = img.getDownloadURL({
        "region": ee.Geometry.Rectangle([*rasterio.transform.array_bounds(h, w, tr)],
                                        str(crs), False),
        "crs": str(crs), "crs_transform": [tr.a, tr.b, tr.c, tr.d, tr.e, tr.f],
        "format": "GEO_TIFF",
    })  # fmt: skip
    r = requests.get(url, timeout=900)
    r.raise_for_status()
    blob = r.content
    if blob[:2] == b"PK":
        z = zipfile.ZipFile(io.BytesIO(blob))
        blob = z.read(z.namelist()[0])
    with rasterio.MemoryFile(blob) as mf, mf.open() as ds:
        a = ds.read()
        # EE can round the right/bottom edge up by one pixel when the region edge sits on a pixel
        # boundary. Trim at most one pixel, and only if the origin and pixel size match exactly.
        t_ee = ds.transform
        aligned = (
            abs(t_ee.c - tr.c) < 1e-6 and abs(t_ee.f - tr.f) < 1e-6
            and abs(t_ee.a - tr.a) < 1e-9 and abs(t_ee.e - tr.e) < 1e-9
        )  # fmt: skip
        assert aligned, (t_ee, tr)
        assert 0 <= ds.height - h <= 1 and 0 <= ds.width - w <= 1, (ds.height, ds.width, h, w)
        a = a[:, :h, :w]
    e_flood, e_valid = a[0] == 1, a[1] == 1
    l_flood, l_valid = local == 1, local != 255
    inside = rasterize([(g, 1) for g in sel.geometry.to_crs(crs)], (h, w), transform=tr,
                       dtype="uint8").astype(bool)  # fmt: skip
    both = e_valid & l_valid & inside
    inter = int((e_flood & l_flood & both).sum())
    union = int(((e_flood | l_flood) & both).sum())
    cell_ha = 100 * 100 / 10_000
    out = {
        "note": "agreement between pipelines on pixels valid in both; neither is ground truth",
        "grid": "100 m, local EPSG grid; local reduced by mode",
        "common_valid_pixels": int(both.sum()),
        "iou": inter / union if union else None,
        "local_flood_ha_common": float((l_flood & both).sum() * cell_ha),
        "gee_flood_ha_common": float((e_flood & both).sum() * cell_ha),
        "per_district": {},
    }
    for row in sel.to_crs(crs).itertuples():
        m = rasterize([(row.geometry, 1)], (h, w), transform=tr, dtype="uint8",
                      all_touched=False).astype(bool) & both  # fmt: skip
        u = int(((e_flood | l_flood) & m).sum())
        out["per_district"][row.shapeName] = {
            "common_valid_ha": float(m.sum() * cell_ha),
            "local_ha": float((l_flood & m).sum() * cell_ha),
            "gee_ha": float((e_flood & m).sum() * cell_ha),
            "iou": int((e_flood & l_flood & m).sum()) / u if u else None,
        }
    (ROOT / "data" / "catalog" / f"{event}_gee_vs_local.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
