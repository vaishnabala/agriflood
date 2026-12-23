import tracemalloc
from pathlib import Path

import dask.array as da
import numpy as np
import pytest
import rasterio
from shapely.geometry import box

from agriflood.data import cog
from agriflood.data.cog import assert_cog
from agriflood.preprocess.align import (
    event_geobox,
    to_crs,
    windows,
    write_cog_windows,
    write_masked_cog,
)


def test_event_geobox_snaps_to_10m_utm_and_covers_the_polygon() -> None:
    poly = box(91.8, 26.2, 91.9, 26.3)  # Assam, UTM zone 46N
    gb = event_geobox(poly, "EPSG:32646", 10)
    a = gb.affine
    assert a.a == 10 and a.e == -10
    assert a.c % 10 == 0 and a.f % 10 == 0  # origin on the 10 m lattice
    minx, miny, maxx, maxy = to_crs(poly, "EPSG:4326", "EPSG:32646").bounds
    gx0, gy1 = a.c, a.f
    gx1, gy0 = a.c + 10 * gb.width, a.f - 10 * gb.height
    assert gx0 <= minx and gy0 <= miny and gx1 >= maxx and gy1 >= maxy
    assert gx0 > minx - 10 and gy1 < maxy + 10 and gx1 < maxx + 10  # but not wastefully larger


def test_same_polygon_gives_identical_grids() -> None:
    poly = box(80.5, 17.0, 81.0, 17.5)
    g1, g2 = event_geobox(poly, "EPSG:32644"), event_geobox(poly, "EPSG:32644")
    assert g1.affine == g2.affine and g1.shape == g2.shape


def test_windows_tile_the_array_exactly() -> None:
    ws = list(windows(100, 130, 64))
    assert sum(int(w.height * w.width) for w in ws) == 100 * 130
    assert len(ws) == 2 * 3


def test_write_masked_cog_values_mask_and_cog_validity(tmp_path: Path) -> None:
    poly = box(91.80, 26.20, 91.83, 26.23)
    gb = event_geobox(poly, "EPSG:32646", 10)
    h, w = gb.height, gb.width
    data = (np.arange(h * w, dtype=np.int32) % 3000).reshape(h, w).astype(np.int16)
    lazy = da.from_array(np.stack([data, data + 1]), chunks=(1, 128, 128))
    mask = to_crs(box(91.805, 26.205, 91.825, 26.225), "EPSG:4326", "EPSG:32646")
    out = write_masked_cog(
        lazy, gb, tmp_path / "a.tif", nodata=-32768, kind="continuous", mask_geom=mask,
        window=256, workers=2, descriptions=("vv_db", "vh_db"),
    )  # fmt: skip
    assert_cog(out)
    with rasterio.open(out) as ds:
        assert ds.count == 2 and ds.nodata == -32768 and ds.dtypes[0] == "int16"
        assert ds.transform == gb.affine and str(ds.crs) == "EPSG:32646"
        assert ds.descriptions == ("vv_db", "vh_db")
        arr = ds.read()
    inside = arr[0] != -32768
    assert 0.2 < inside.mean() < 0.9  # polygon covers part of the grid
    assert not inside[0, 0] and not inside[-1, -1]  # corners outside the mask
    np.testing.assert_array_equal(arr[0][inside], data[inside])  # values untouched inside
    np.testing.assert_array_equal(arr[1][inside], data[inside] + 1)


def test_shape_mismatch_rejected(tmp_path: Path) -> None:
    gb = event_geobox(box(91.80, 26.20, 91.81, 26.21), "EPSG:32646")
    with pytest.raises(ValueError, match="does not match geobox"):
        write_masked_cog(
            da.zeros((1, 5, 5), dtype="int16"), gb, tmp_path / "x.tif", nodata=0, kind="categorical"
        )


def test_peak_memory_bounded_by_window_not_grid(tmp_path: Path) -> None:
    gb = event_geobox(box(91.80, 26.20, 91.95, 26.35), "EPSG:32646", 10)  # ~1.6k x 1.7k px
    lazy = (
        da.random.default_rng(0)
        .integers(0, 100, size=(2, gb.height, gb.width), chunks=(1, 256, 256))
        .astype("int16")
    )
    tracemalloc.start()
    write_masked_cog(
        lazy, gb, tmp_path / "m.tif", nodata=-1, kind="continuous", window=256, workers=2
    )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    whole = 2 * gb.height * gb.width * 2  # bytes of the full int16 stack
    assert peak < max(0.6 * whole, 16 * 2**20), (
        f"peak {peak / 2**20:.1f} MiB vs whole {whole / 2**20:.1f} MiB"
    )


def test_windows_outside_valid_geom_are_skipped_without_computing(tmp_path: Path) -> None:
    gb = event_geobox(box(91.80, 26.20, 91.90, 26.30), "EPSG:32646", 10)
    h, w = gb.height, gb.width
    computed: list[tuple[int, int]] = []

    def block(x: np.ndarray, block_info: dict | None = None) -> np.ndarray:
        loc = block_info[0]["array-location"]  # type: ignore[index]
        computed.append((loc[1][0], loc[2][0]))
        return np.full(x.shape, 7, dtype=np.int16)

    lazy = da.zeros((1, h, w), chunks=(1, 256, 256), dtype="int16").map_blocks(block, dtype="int16")
    # valid data only in the left third of the grid (like a scene footprint)
    left = to_crs(box(91.80, 26.20, 91.833, 26.30), "EPSG:4326", "EPSG:32646")
    out = write_masked_cog(
        lazy, gb, tmp_path / "v.tif", nodata=-1, kind="continuous", valid_geom=left,
        window=256, workers=2,
    )  # fmt: skip
    with rasterio.open(out) as ds:
        arr = ds.read(1)
    assert (arr[:, : w // 4] == 7).all()  # inside the footprint: computed
    assert (arr[:, -w // 4 :] == -1).all()  # far outside: nodata
    assert computed and max(c for _, c in computed) < w  # something was computed ...
    n_all = len(list(windows(h, w, 256)))
    assert (
        len({(r, c) for r, c in computed}) < n_all * 4
    )  # ... but far fewer chunks than a full pass
    assert all(c < w * 0.6 for _, c in computed)  # no chunk computed in the far-right windows


def test_translate_to_cog_leaves_no_partial_file_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(src: str, dst: str, *args: object, **kwargs: object) -> None:
        Path(dst).write_bytes(b"half")
        raise RuntimeError("killed")

    monkeypatch.setattr(cog, "cog_translate", boom)
    out = tmp_path / "out.tif"
    with pytest.raises(RuntimeError):
        cog.translate_to_cog(tmp_path / "src.tif", out, kind="continuous")
    assert not out.exists()


def test_write_cog_windows_resumes_without_rereading_finished_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rasterio.windows import Window as Win

    monkeypatch.setenv("AGRIFLOOD_TMP", str(tmp_path / "scratch"))
    gb = event_geobox(box(80.0, 17.0, 80.05, 17.05), "EPSG:32644", 10)
    calls: list[tuple[int, int]] = []
    fail_at = {"n": 3}

    def read(w: Win) -> np.ndarray:
        calls.append((int(w.row_off), int(w.col_off)))
        if fail_at["n"] and len(calls) == fail_at["n"]:
            raise OSError("killed")
        return np.full((1, int(w.height), int(w.width)), 7, np.uint8)

    out = tmp_path / "o.tif"
    kw = {"bands": 1, "dtype": "uint8", "nodata": 0, "kind": "categorical", "window": 256}
    with pytest.raises(OSError):
        write_cog_windows(read, gb, out, checkpoint_every=1, **kw)  # type: ignore[arg-type]
    first_pass = list(calls)
    assert not out.exists()
    calls.clear()
    fail_at["n"] = 0
    write_cog_windows(read, gb, out, checkpoint_every=1, **kw)  # type: ignore[arg-type]
    assert not set(calls) & set(first_pass[:2])  # the two finished windows are not read again
    with rasterio.open(out) as ds:
        assert (ds.read(1) == 7).all()
    assert not list((tmp_path / "scratch" / "resume").glob("*"))  # work folder cleaned up
