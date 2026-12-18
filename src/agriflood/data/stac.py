"""STAC search on Microsoft Planetary Computer and item-ID recording.

Query builders are pure functions (unit-testable offline).
Only ``search_items`` touches the network.
Signing of asset URLs (planetary_computer.sign) happens at download time, never in the catalog.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pystac
from pystac_client import Client

from agriflood.core.config import BBox, DateRange, Event

STAC_API = "https://planetarycomputer.microsoft.com/api/stac/v1"
S1_RTC = "sentinel-1-rtc"
S2_L2A = "sentinel-2-l2a"

Query = dict[str, Any]


def date_interval(window: DateRange) -> str:
    """Inclusive date window as a STAC datetime interval."""
    return f"{window[0].isoformat()}/{window[1].isoformat()}"


def build_query(
    collection: str, bbox: BBox, window: DateRange, *, max_cloud_cover: int | None = None
) -> Query:
    q: Query = {"collections": [collection], "bbox": list(bbox), "datetime": date_interval(window)}
    if max_cloud_cover is not None:
        q["query"] = {"eo:cloud_cover": {"lte": max_cloud_cover}}
    return q


def event_queries(event: Event, bbox: BBox) -> dict[str, Query]:
    """All searches an event needs: S1 pre/flood/kharif, S2 kharif (cloud-filtered)."""
    cc = event.max_cloud_cover
    return {
        "s1_pre": build_query(S1_RTC, bbox, event.pre_flood),
        "s1_flood": build_query(S1_RTC, bbox, event.flood),
        "s1_kharif": build_query(S1_RTC, bbox, event.kharif),
        "s2_kharif": build_query(S2_L2A, bbox, event.kharif, max_cloud_cover=cc),
    }


def search_items(query: Query, client: Client | None = None) -> list[pystac.Item]:
    cl = client or Client.open(STAC_API)
    return list(cl.search(**query).items())


def item_record(item: pystac.Item) -> dict[str, Any]:
    p = item.properties
    keep = (
        "platform",
        "sat:orbit_state",
        "sat:relative_orbit",
        "sar:instrument_mode",
        "sar:polarizations",
        "eo:cloud_cover",
        "s2:mgrs_tile",
        "s2:processing_baseline",
        "proj:code",
    )
    when = item.datetime
    return {
        "id": item.id,
        "collection": item.collection_id,
        "datetime": when.isoformat() if isinstance(when, dt.datetime) else None,
        **{k: p[k] for k in keep if k in p},
    }


def build_catalog(
    event_key: str, bbox: BBox, queries: dict[str, Query], found: dict[str, Iterable[pystac.Item]]
) -> dict[str, Any]:
    """Deterministic catalog (sorted by datetime then id; no wall-clock timestamps)."""
    searches: dict[str, Any] = {}
    for name, q in queries.items():
        recs = sorted((item_record(i) for i in found[name]), key=lambda r: (r["datetime"], r["id"]))
        searches[name] = {"query": q, "count": len(recs), "items": recs}
    return {
        "event": event_key,
        "stac_api": STAC_API,
        "bbox": [round(v, 4) for v in bbox],
        "searches": searches,
    }


def write_event_catalog(catalog: dict[str, Any], directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{catalog['event']}.json"
    path.write_text(json.dumps(catalog, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def item_ids(catalog: dict[str, Any], search: str) -> list[str]:
    return [r["id"] for r in catalog["searches"][search]["items"]]
