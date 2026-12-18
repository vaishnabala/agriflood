import datetime as dt
import json
from pathlib import Path

import pystac

from agriflood.core.config import Event
from agriflood.data.stac import (
    build_catalog,
    build_query,
    date_interval,
    event_queries,
    item_ids,
    item_record,
    write_event_catalog,
)

BBOX = (80.0, 16.0, 82.0, 18.0)
EVENT = Event.model_validate(
    {
        "name": "t",
        "role": "primary",
        "bbox": BBOX,
        "pre_flood": ("2022-07-01", "2022-07-08"),
        "flood": ("2022-07-12", "2022-07-20"),
        "kharif": ("2022-06-01", "2022-10-31"),
        "max_cloud_cover": 40,
    }
)


def _item(
    id_: str, when: dt.datetime, coll: str = "sentinel-1-rtc", **props: object
) -> pystac.Item:
    it = pystac.Item(
        id_, geometry=None, bbox=None, datetime=when, properties=dict(props), collection=coll
    )
    return it


def test_date_interval_inclusive() -> None:
    assert date_interval(EVENT.flood) == "2022-07-12/2022-07-20"


def test_build_query_cloud_filter_only_when_requested() -> None:
    q = build_query("sentinel-2-l2a", BBOX, EVENT.kharif, max_cloud_cover=40)
    assert q["query"] == {"eo:cloud_cover": {"lte": 40}}
    assert "query" not in build_query("sentinel-1-rtc", BBOX, EVENT.flood)


def test_event_queries_cover_expected_searches() -> None:
    qs = event_queries(EVENT, BBOX)
    assert set(qs) == {"s1_pre", "s1_flood", "s1_kharif", "s2_kharif"}
    assert qs["s1_pre"]["collections"] == ["sentinel-1-rtc"]
    assert qs["s1_flood"]["datetime"] == "2022-07-12/2022-07-20"
    assert qs["s2_kharif"]["query"]["eo:cloud_cover"]["lte"] == 40
    assert all(q["bbox"] == list(BBOX) for q in qs.values())


def test_item_record_keeps_only_selected_properties() -> None:
    it = _item(
        "S1A_X",
        dt.datetime(2022, 7, 2, 0, 30, tzinfo=dt.UTC),
        **{"platform": "SENTINEL-1A", "sat:relative_orbit": 19, "secret": "x"},
    )
    r = item_record(it)
    assert r["id"] == "S1A_X" and r["sat:relative_orbit"] == 19 and "secret" not in r


def test_catalog_sorted_deterministic_and_roundtrips(tmp_path: Path) -> None:
    a = _item("b", dt.datetime(2022, 7, 2, tzinfo=dt.UTC))
    b = _item("a", dt.datetime(2022, 7, 2, tzinfo=dt.UTC))
    c = _item("z", dt.datetime(2022, 7, 1, tzinfo=dt.UTC))
    qs = {"s1_pre": build_query("sentinel-1-rtc", BBOX, EVENT.pre_flood)}
    cat1 = build_catalog("ev", BBOX, qs, {"s1_pre": [a, b, c]})
    cat2 = build_catalog("ev", BBOX, qs, {"s1_pre": [c, b, a]})
    assert cat1 == cat2
    assert item_ids(cat1, "s1_pre") == ["z", "a", "b"]
    path = write_event_catalog(cat1, tmp_path)
    assert json.loads(path.read_text(encoding="utf-8")) == cat1
    assert cat1["searches"]["s1_pre"]["count"] == 3
