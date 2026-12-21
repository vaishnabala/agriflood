"""Sen1Floods11 chips as tensors: (S1 dB [2] + S2 reflectance [6]), label {0,1,-1}."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import rasterio
import torch
from torch.utils.data import Dataset

from agriflood.data.sen1floods11 import S2_BAND_ORDER

Arr = npt.NDArray[Any]
IGNORE = -1
LABEL_PRODUCTS = {"hand": "LabelHand", "weak": "S1OtsuLabelHand"}


@dataclass(frozen=True)
class Norm:
    mean: tuple[float, ...]
    std: tuple[float, ...]


def split_chips(rows: list[dict[str, Any]], split: dict[str, list[str]]) -> dict[str, list[str]]:
    """Assign chips by COUNTRY. Raises if a country is listed twice or a chip's country nowhere."""
    seen = [c for names in split.values() for c in names]
    if len(seen) != len(set(seen)):
        raise ValueError("a country appears in more than one split")
    unknown = {r["country"] for r in rows} - set(seen)
    if unknown:
        raise ValueError(f"countries not assigned to a split: {sorted(unknown)}")
    return {
        name: sorted(r["chip"] for r in rows if r["country"] in countries)
        for name, countries in split.items()
    }


def take_fraction(chips: Sequence[str], fraction: float, seed: int) -> list[str]:
    """Nested, seeded subset: the 10 % set is contained in the 25 % set."""
    order = np.random.default_rng(seed).permutation(len(chips))
    n = max(1, round(fraction * len(chips)))
    return sorted(chips[i] for i in order[:n])


def read_chip(
    root: Path, chip: str, s2_bands: Sequence[str], label_product: str = "LabelHand"
) -> tuple[Arr, Arr]:
    """(float32 [2+n, h, w] with NaN where S1 is missing, int8 label with -1 = ignore)."""
    base = root / "data" / "flood_events" / "HandLabeled"
    with rasterio.open(base / "S1Hand" / f"{chip}_S1Hand.tif") as ds:
        s1 = ds.read().astype(np.float32)
    with rasterio.open(base / "S2Hand" / f"{chip}_S2Hand.tif") as ds:
        idx = [S2_BAND_ORDER.index(b) + 1 for b in s2_bands]
        s2 = ds.read(idx).astype(np.float32) / 10000.0
    with rasterio.open(base / label_product / f"{chip}_{label_product}.tif") as ds:
        label = ds.read(1).astype(np.int8)
    label[~np.isin(label, (0, 1))] = IGNORE
    label[~np.isfinite(s1).all(axis=0)] = IGNORE  # no SAR: nothing to learn or score
    return np.concatenate([s1, s2]), label


def compute_norm(images: Sequence[Arr], step: int = 8) -> Norm:
    """Per-channel mean/std from TRAIN images only (subsampled), ignoring NaN."""
    x = np.concatenate([im[:, ::step, ::step].reshape(im.shape[0], -1) for im in images], axis=1)
    return Norm(tuple(np.nanmean(x, axis=1).tolist()), tuple(np.nanstd(x, axis=1).tolist()))


def normalise(image: Arr, norm: Norm) -> Arr:
    """Standardise; missing values become 0 (= the training mean)."""
    mean = np.asarray(norm.mean, np.float32)[:, None, None]
    std = np.asarray(norm.std, np.float32)[:, None, None]
    out: Arr = np.nan_to_num((image - mean) / std).astype(np.float32)
    return out


class ChipDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Preloaded chips. With ``crop``: random crop, flips and 90-degree turns (SAR-safe: no
    colour or intensity jitter). Without: the full chip, for evaluation."""

    def __init__(
        self, images: Sequence[Arr], labels: Sequence[Arr], norm: Norm, *,
        crop: int | None = None, seed: int = 0,
    ) -> None:  # fmt: skip
        self.images = [normalise(im, norm) for im in images]
        self.labels = list(labels)
        self.crop = crop
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = self.images[i], self.labels[i]
        if self.crop is not None:
            h, w = y.shape
            r = int(self.rng.integers(0, h - self.crop + 1))
            c = int(self.rng.integers(0, w - self.crop + 1))
            x, y = (
                x[:, r : r + self.crop, c : c + self.crop],
                y[r : r + self.crop, c : c + self.crop],
            )
            k = int(self.rng.integers(0, 4))
            x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k)
            if self.rng.random() < 0.5:
                x, y = x[:, :, ::-1], y[:, ::-1]
        return torch.from_numpy(x.copy()), torch.from_numpy(y.astype(np.int64))
