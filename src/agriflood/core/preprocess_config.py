"""Typed loading of config/preprocess.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_PREPROCESS_PATH = Path(__file__).resolve().parents[3] / "config" / "preprocess.yaml"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Grid(_Frozen):
    resolution_m: float = Field(gt=0)
    crs: dict[str, str]


class Speckle(_Frozen):
    method: Literal["lee", "none"]
    size: int = Field(ge=3)
    enl: float = Field(gt=0)


class S1Config(_Frozen):
    bands: tuple[str, ...]
    store_dtype: Literal["int16", "float32"]
    db_scale: float = Field(gt=0)
    nodata_int16: int
    min_linear: float = Field(gt=0)
    speckle: Speckle
    selected_groups: dict[str, list[str]] = Field(default_factory=dict)
    min_district_coverage: float = Field(ge=0, le=1)


class S2Config(_Frozen):
    bands: tuple[str, ...]
    scl_mask_classes: tuple[int, ...]
    mask_dilate_px: int = Field(ge=0)
    resolution_m: int = Field(default=20, gt=0)
    composites: dict[str, dict[str, list[str]]] = Field(default_factory=dict)
    boa_offset_baseline: str
    boa_offset: int
    scale: float = Field(gt=0)


class JRCConfig(_Frozen):
    permanent_occurrence_pct: int = Field(ge=0, le=100)


class DEMConfig(_Frozen):
    collection: str
    slope_flag_deg: float = Field(gt=0, lt=90)


class ChipsConfig(_Frozen):
    size: int = Field(ge=16)
    min_valid_frac: float = Field(ge=0, le=1)


class ComputeConfig(_Frozen):
    dask_workers: int = Field(ge=1)
    io_workers: int = Field(ge=1)
    chunk_px: int = Field(ge=256)


class PreprocessConfig(_Frozen):
    grid: Grid
    s1: S1Config
    s2: S2Config
    jrc: JRCConfig
    dem: DEMConfig
    chips: ChipsConfig
    compute: ComputeConfig

    @model_validator(mode="after")
    def _odd_speckle_window(self) -> PreprocessConfig:
        if self.s1.speckle.size % 2 == 0:
            raise ValueError("speckle window size must be odd")
        return self


def load_preprocess(path: Path | None = None) -> PreprocessConfig:
    with open(path or DEFAULT_PREPROCESS_PATH, encoding="utf-8") as f:
        return PreprocessConfig.model_validate(yaml.safe_load(f))
