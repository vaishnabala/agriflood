import base64
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from agriflood.data import sen1floods11 as s1f

PRODUCT_BANDS = s1f.EXPECTED_BANDS


def _write(
    path: Path,
    bands: int,
    *,
    data: np.ndarray | None = None,
    x0: float = 0.0,
    dtype: str = "float32",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = data if data is not None else np.zeros((bands, 8, 8), dtype=dtype)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=8,
        width=8,
        count=bands,
        dtype=arr.dtype,
        crs="EPSG:4326",
        transform=from_origin(x0, 1.0, 0.1, 0.1),
    ) as ds:
        ds.write(arr)


def make_chip(root: Path, chip: str, *, label: np.ndarray | None = None, x0: float = 0.0) -> None:
    base = root / "data" / "flood_events" / "HandLabeled"
    for product, n in PRODUCT_BANDS.items():
        data = None
        if product == "LabelHand":
            data = (label if label is not None else np.zeros((8, 8))).astype("int16")[None]
        _write(base / product / f"{chip}_{product}.tif", n, data=data, x0=x0)


def test_md5_hex_and_names() -> None:
    raw = bytes(range(16))
    assert s1f.md5_hex(base64.b64encode(raw).decode()) == raw.hex()
    assert s1f.chip_name("v1.1/x/Bolivia_103757_S1Hand.tif") == "Bolivia_103757"
    assert s1f.country_of("Sri-Lanka_5079") == "Sri-Lanka"


def test_read_split(tmp_path: Path) -> None:
    p = tmp_path / "s.csv"
    p.write_text(
        "Ghana_1_S1Hand.tif,Ghana_1_LabelHand.tif\nIndia_2_S1Hand.tif,India_2_LabelHand.tif\n"
    )
    assert s1f.read_split(p) == ["Ghana_1", "India_2"]


def test_validate_chip_ok(tmp_path: Path) -> None:
    lab = np.zeros((8, 8))
    lab[:2] = 1
    lab[6:] = -1
    make_chip(tmp_path, "Ghana_1", label=lab)
    info = s1f.validate_chip(tmp_path, "Ghana_1")
    assert info["country"] == "Ghana" and info["shape"] == [8, 8]
    assert info["valid_frac"] == pytest.approx(0.75)
    assert info["water_frac_of_valid"] == pytest.approx(2 / 6)


def test_validate_chip_rejects_bad_label_values(tmp_path: Path) -> None:
    make_chip(tmp_path, "Ghana_1", label=np.full((8, 8), 2))
    with pytest.raises(ValueError, match="unexpected label values"):
        s1f.validate_chip(tmp_path, "Ghana_1")


def test_validate_chip_rejects_wrong_band_count(tmp_path: Path) -> None:
    make_chip(tmp_path, "Ghana_1")
    _write(tmp_path / "data/flood_events/HandLabeled/S1Hand/Ghana_1_S1Hand.tif", 3)
    with pytest.raises(ValueError, match="3 bands"):
        s1f.validate_chip(tmp_path, "Ghana_1")


def test_validate_chip_rejects_grid_mismatch(tmp_path: Path) -> None:
    make_chip(tmp_path, "Ghana_1")
    _write(tmp_path / "data/flood_events/HandLabeled/S1Hand/Ghana_1_S1Hand.tif", 2, x0=5.0)
    with pytest.raises(ValueError, match="identical grid"):
        s1f.validate_chip(tmp_path, "Ghana_1")


def _splits(root: Path, mapping: dict[str, list[str]]) -> None:
    d = root / "splits" / "flood_handlabeled"
    d.mkdir(parents=True)
    for s in s1f.SPLITS:
        rows = [f"{c}_S1Hand.tif,{c}_LabelHand.tif" for c in mapping.get(s, [])]
        (d / f"flood_{s}_data.csv").write_text("\n".join(rows) + ("\n" if rows else ""))


def test_manifest_assigns_splits_sorted(tmp_path: Path) -> None:
    for c in ("India_2", "Ghana_1", "Bolivia_3"):
        make_chip(tmp_path, c)
    _splits(tmp_path, {"train": ["India_2", "Ghana_1"], "bolivia": ["Bolivia_3"]})
    rows = s1f.build_manifest(tmp_path)
    assert [(r["chip"], r["split"]) for r in rows] == [
        ("Bolivia_3", "bolivia"),
        ("Ghana_1", "train"),
        ("India_2", "train"),
    ]


def test_manifest_rejects_chip_in_two_splits(tmp_path: Path) -> None:
    make_chip(tmp_path, "Ghana_1")
    _splits(tmp_path, {"train": ["Ghana_1"], "test": ["Ghana_1"]})
    with pytest.raises(ValueError, match="appears in splits"):
        s1f.build_manifest(tmp_path)


class _Resp:
    def __init__(self, body: dict[str, Any]) -> None:
        self._b = body

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self._b


class _Pager:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, params: dict[str, Any], timeout: int) -> _Resp:
        self.calls.append(params)
        if "pageToken" not in params:
            return _Resp({"items": [{"name": "a"}], "nextPageToken": "t"})
        return _Resp({"items": [{"name": "b"}]})


def test_list_objects_follows_pagination() -> None:
    pager = _Pager()
    out = s1f.list_objects("p/", session=pager)  # type: ignore[arg-type]
    assert [o["name"] for o in out] == ["a", "b"] and len(pager.calls) == 2


def test_validate_chip_tolerates_float_noise_in_transform(tmp_path: Path) -> None:
    make_chip(tmp_path, "Ghana_1")
    _write(tmp_path / "data/flood_events/HandLabeled/S1Hand/Ghana_1_S1Hand.tif", 2, x0=1e-12)
    assert s1f.validate_chip(tmp_path, "Ghana_1")["chip"] == "Ghana_1"
