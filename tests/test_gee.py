"""The Earth Engine calls, checked against a mock (no network, no credentials)."""

import os
from unittest.mock import MagicMock

import pytest

from agriflood.gee import flood as gf


def test_collection_filters() -> None:
    ee = MagicMock()
    gf.s1_mosaic(ee, "aoi", ("2022-07-12", "2022-07-20"))
    ee.ImageCollection.assert_called_once_with("COPERNICUS/S1_GRD")
    ee.Date.assert_called_once_with("2022-07-20")  # end day must be included
    ee.Filter.eq.assert_called_once_with("instrumentMode", "IW")
    assert [c.args[1] for c in ee.Filter.listContains.call_args_list] == ["VV", "VH"]


def test_area_reduction_uses_the_native_scale() -> None:
    ee, image = MagicMock(), MagicMock()
    gf.area_per_district(ee, image, "districts")
    hectares = image.multiply.return_value.divide.return_value
    assert hectares.reduceRegions.call_args.kwargs["scale"] == 10
    assert hectares.reduceRegions.call_args.kwargs["collection"] == "districts"


def test_export_starts_the_task() -> None:
    ee = MagicMock()
    task = gf.export_flood(ee, "img", "aoi", "name")
    task.start.assert_called_once()


@pytest.mark.gee
def test_live_connection() -> None:
    project = os.environ.get("EE_PROJECT")
    if not project:
        pytest.skip("no Earth Engine credentials (EE_PROJECT unset)")
    import ee

    try:
        ee.Initialize(project=project)
    except Exception as exc:
        pytest.skip(f"Earth Engine not available: {type(exc).__name__}")
    assert ee.Number(2).add(3).getInfo() == 5


def test_status_rule_uses_the_cutoff() -> None:
    assert gf.status_for(95.0, 80.0) == "ok"
    assert gf.status_for(80.0, 80.0) == "ok"
    assert gf.status_for(40.0, 80.0) == "partially_observed"
