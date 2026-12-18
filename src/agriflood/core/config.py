"""Typed loading of config/events.yaml."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

DEFAULT_EVENTS_PATH = Path(__file__).resolve().parents[3] / "config" / "events.yaml"

DateRange = tuple[dt.date, dt.date]
BBox = tuple[float, float, float, float]


class Event(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    role: Literal["primary", "domain_shift"]
    # AOI: either named districts (geoBoundaries ADM2 `shapeName`, bbox derived + buffered)
    # or an explicit bbox (west, south, east, north) in EPSG:4326.
    districts: tuple[str, ...] = ()
    aoi_buffer_deg: float = 0.05
    bbox: BBox | None = None
    pre_flood: DateRange
    flood: DateRange
    kharif: DateRange
    max_cloud_cover: int = 40

    @field_validator("bbox")
    @classmethod
    def _valid_bbox(cls, v: BBox | None) -> BBox | None:
        if v is None:
            return v
        w, s, e, n = v
        if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
            raise ValueError(f"invalid bbox (west, south, east, north): {v}")
        return v

    @field_validator("pre_flood", "flood", "kharif")
    @classmethod
    def _ordered(cls, v: DateRange) -> DateRange:
        if v[0] > v[1]:
            raise ValueError(f"date range start after end: {v}")
        return v

    @model_validator(mode="after")
    def _checks(self) -> Event:
        if self.pre_flood[1] >= self.flood[0]:
            raise ValueError("pre_flood window must end before flood window starts")
        if not self.districts and self.bbox is None:
            raise ValueError("an event needs `districts` or an explicit `bbox`")
        if self.aoi_buffer_deg < 0:
            raise ValueError("aoi_buffer_deg must be >= 0")
        return self


class EventsConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int
    events: dict[str, Event]


def load_events(path: Path | None = None) -> EventsConfig:
    """Load and validate the events config (never hard-code AOIs or dates)."""
    with open(path or DEFAULT_EVENTS_PATH, encoding="utf-8") as f:
        return EventsConfig.model_validate(yaml.safe_load(f))
