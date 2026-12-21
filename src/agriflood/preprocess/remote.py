"""Robust reads from cloud COGs: HTTP timeouts (stalls must not hang a job) and retries."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import odc.stac
import rasterio

HTTP_OPTIONS: dict[str, Any] = {
    "GDAL_HTTP_CONNECTTIMEOUT": "20",
    "GDAL_HTTP_TIMEOUT": "120",
    # abort a transfer that stays under 1 kB/s for 60 s (the "connected but silent" hang)
    "GDAL_HTTP_LOW_SPEED_LIMIT": "1000",
    "GDAL_HTTP_LOW_SPEED_TIME": "60",
    "GDAL_HTTP_MAX_RETRY": "4",
    "GDAL_HTTP_RETRY_DELAY": "5",
}


def configure_http() -> None:
    odc.stac.configure_rio(cloud_defaults=True, **HTTP_OPTIONS)


def with_retries[T](
    fn: Callable[[], T], *, attempts: int = 4, delay_s: float = 10.0,
    sleep: Callable[[float], None] = time.sleep,
) -> T:  # fmt: skip
    """Run ``fn``; on an I/O error wait and run it again (``fn`` should re-sign its URLs)."""
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except (OSError, RuntimeError, rasterio.errors.RasterioError) as exc:
            if attempt == attempts:
                raise
            print(f"    retry {attempt} after {type(exc).__name__}: {exc}", flush=True)
            sleep(delay_s * attempt)
    raise ValueError("attempts must be at least 1")
