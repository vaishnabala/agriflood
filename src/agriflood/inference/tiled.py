"""Sliding-window inference with overlap blending (no seams at tile borders)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

Arr = npt.NDArray[Any]


def tile_origins(length: int, tile: int, stride: int) -> list[int]:
    """Start offsets covering [0, length); the last tile is flush with the end."""
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile, stride))
    return [*starts, length - tile]


def blend_weights(tile: int, overlap: int) -> Arr:
    """2-D window that is 1 in the middle and ramps down (never to 0) across the overlap."""
    ramp = np.ones(tile, np.float32)
    if overlap > 0:
        edge = np.arange(1, overlap + 1, dtype=np.float32) / (overlap + 1)
        ramp[:overlap] = edge
        ramp[-overlap:] = edge[::-1]
    return np.asarray(np.outer(ramp, ramp), dtype=np.float32)


def predict_tiled(
    x: Arr,
    predict: Callable[[Arr], Arr],
    *,
    tile: int = 256,
    overlap: int = 64,
    batch: int = 4,
) -> Arr:
    """``predict`` maps (b, c, tile, tile) -> (b, tile, tile) scores; returns (h, w) blended.

    Inputs smaller than a tile are reflect-padded."""
    if not 0 <= overlap < tile:
        raise ValueError("need 0 <= overlap < tile")
    _, h, w = x.shape
    pad_h, pad_w = max(0, tile - h), max(0, tile - w)
    if pad_h or pad_w:
        x = np.pad(x, ((0, 0), (0, pad_h), (0, pad_w)), mode="symmetric")
    hp, wp = x.shape[1:]
    total = np.zeros((hp, wp), np.float32)
    weight = np.zeros((hp, wp), np.float32)
    win = blend_weights(tile, overlap)
    origins = [
        (r, c)
        for r in tile_origins(hp, tile, tile - overlap)
        for c in tile_origins(wp, tile, tile - overlap)
    ]
    for i in range(0, len(origins), batch):
        group = origins[i : i + batch]
        scores = predict(np.stack([x[:, r : r + tile, c : c + tile] for r, c in group]))
        for (r, c), s in zip(group, scores, strict=True):
            total[r : r + tile, c : c + tile] += s * win
            weight[r : r + tile, c : c + tile] += win
    return np.asarray((total / weight)[:h, :w], dtype=np.float32)
