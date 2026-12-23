"""Cloud Optimized GeoTIFF writing and validation.

Resampling rule used for overviews: ``nearest`` for categorical masks (never invent classes),
``average`` for continuous fields.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.shutil import copy as rio_copy
from rasterio.transform import Affine
from rio_cogeo.cogeo import cog_translate, cog_validate
from rio_cogeo.profiles import cog_profiles

Kind = Literal["categorical", "continuous"]


def write_cog(
    array: npt.NDArray[np.generic],
    transform: Affine,
    crs: CRS | str,
    path: Path,
    *,
    kind: Kind,
    nodata: float | None = None,
    blocksize: int = 512,
) -> Path:
    """Write ``array`` (bands, rows, cols) as a deflate-compressed, tiled COG with overviews."""
    if array.ndim != 3:
        raise ValueError("array must be (bands, rows, cols)")
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = cog_profiles.get("deflate").copy()  # type: ignore[no-untyped-call]
    profile.update(blockxsize=blocksize, blockysize=blocksize)
    with MemoryFile() as mem:
        with mem.open(
            driver="GTiff",
            height=array.shape[1],
            width=array.shape[2],
            count=array.shape[0],
            dtype=array.dtype,
            crs=crs,
            transform=transform,
            nodata=nodata,
        ) as src:
            src.write(array)
        with mem.open() as src:
            cog_translate(
                src,
                str(path),
                profile,
                nodata=nodata,
                overview_resampling="nearest" if kind == "categorical" else "average",
                overview_level=None,
                quiet=True,
                in_memory=True,
            )
    return path


def translate_to_cog(
    src_path: Path, dst_path: Path, *, kind: Kind, nodata: float | None = None, blocksize: int = 512
) -> Path:
    """Convert an on-disk raster to a COG without loading it whole (block-wise)."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    # Write next to the target, then rename: a killed run must never leave a half-written
    # file under the final name (idempotent jobs trust files that exist).
    part = dst_path.with_name(dst_path.name + ".part")
    part.unlink(missing_ok=True)
    # GDAL's COG driver streams in C. rio-cogeo's cog_translate stalled for 2.5+ h at 100% CPU on a
    # 4-band 32119 x 28507 raster where this takes 10 s (failures_log 2026-12-23, Phase 7).
    rio_copy(
        str(src_path), str(part), driver="COG", compress="deflate", blocksize=blocksize,
        overview_resampling="nearest" if kind == "categorical" else "average",
        num_threads="ALL_CPUS",
    )  # fmt: skip
    part.replace(dst_path)
    return dst_path


def validate_cog(path: Path) -> tuple[bool, list[str], list[str]]:
    """(is_valid, errors, warnings) from rio-cogeo's validator."""
    return cog_validate(str(path))


def assert_cog(path: Path) -> None:
    ok, errors, _ = validate_cog(path)
    if not ok:
        raise ValueError(f"{path.name} is not a valid COG: {errors}")


def cog_summary(path: Path) -> dict[str, object]:
    with rasterio.open(path) as ds:
        return {
            "path": path.name,
            "crs": str(ds.crs),
            "shape": [ds.count, ds.height, ds.width],
            "dtype": ds.dtypes[0],
            "nodata": ds.nodata,
            "blocks": list(ds.block_shapes[0]),
            "overviews": ds.overviews(1),
            "compression": ds.compression.value if ds.compression else None,
            "bounds": [round(v, 6) for v in ds.bounds],
            "bytes": path.stat().st_size,
        }


__all__ = ["Resampling", "assert_cog", "cog_summary", "validate_cog", "write_cog"]
