"""ESA WorldCover (cropland) and JRC Global Surface Water (permanent water), clipped to an AOI.

Both come from the Planetary Computer STAC. Clipping stays on the native lon/lat grid;
reprojection to the common UTM 10 m grid is Phase 2.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from pathlib import Path

import pystac
import rasterio
from pystac_client import Client
from rasterio.merge import merge

from agriflood.core.config import BBox
from agriflood.data.cog import Kind, translate_to_cog
from agriflood.data.stac import STAC_API

WORLDCOVER = "esa-worldcover"
JRC_GSW = "jrc-gsw"
WORLDCOVER_CROPLAND = 40  # ESA WorldCover class value for cropland


def find_items(
    collection: str, bbox: BBox, *, datetime: str | None = None, client: Client | None = None
) -> list[pystac.Item]:
    cl = client or Client.open(STAC_API)
    kw: dict[str, object] = {"collections": [collection], "bbox": list(bbox)}
    if datetime:
        kw["datetime"] = datetime
    return sorted(cl.search(**kw).items(), key=lambda i: i.id)  # type: ignore[arg-type]


def mosaic_to_cog(
    hrefs: Sequence[str],
    bbox: BBox,
    out_path: Path,
    *,
    kind: Kind,
    nodata: float | None = None,
    mem_limit_mb: int = 256,
) -> Path:
    """Mosaic tiles, cut to ``bbox`` and write a COG, never holding the mosaic in RAM.

    rasterio's chunked merge writes a temporary GeoTIFF on disk (``mem_limit_mb`` per chunk);
    the COG is then built block by block from that file.
    """
    if not hrefs:
        raise ValueError("no tiles to mosaic")
    with ExitStack() as stack:
        dss = [stack.enter_context(rasterio.open(h)) for h in hrefs]
        crs = dss[0].crs
        if any(d.crs != crs for d in dss):
            raise ValueError("tiles have different CRS")
        nd = nodata if nodata is not None else dss[0].nodata
        tmp_dir = Path(tempfile.mkdtemp(prefix="agriflood_mosaic_"))
        try:
            tmp = tmp_dir / "mosaic.tif"
            merge(
                dss,
                bounds=bbox,
                nodata=nd,
                dst_path=str(tmp),
                dst_kwds={
                    "tiled": True,
                    "blockxsize": 512,
                    "blockysize": 512,
                    "compress": "deflate",
                },
                mem_limit=mem_limit_mb,
            )
            return translate_to_cog(tmp, out_path, kind=kind, nodata=nd)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def signed_hrefs(items: Sequence[pystac.Item], asset: str, sign: Callable[[str], str]) -> list[str]:
    return [sign(i.assets[asset].href) for i in items]
