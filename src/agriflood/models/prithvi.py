"""Prithvi-EO-2.0 (TerraTorch) encoder with a small convolutional segmentation head.

Optical only: it uses the S2 channels of the shared [VV, VH, S2...] input. Prithvi is built for
224 x 224 inputs, so larger chips are tiled with overlap and averaged.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

from agriflood.inference.tiled import tile_origins

VARIANTS = {"prithvi_tiny": "prithvi_eo_v2_tiny_tl", "prithvi_100": "prithvi_eo_v2_100_tl"}
BANDS = ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]  # = B2, B3, B4, B8A, B11, B12
TILE = 224


def tile_forward(
    fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, tile: int = TILE, stride: int = 160
) -> torch.Tensor:
    """Apply ``fn`` ((b,c,tile,tile) -> (b,1,tile,tile)) over overlapping tiles and average."""
    _, _, h, w = x.shape
    if h == tile and w == tile:
        return fn(x)
    pad_h, pad_w = max(0, tile - h), max(0, tile - w)
    xp = nn.functional.pad(x, (0, pad_w, 0, pad_h), mode="replicate") if pad_h or pad_w else x
    hp, wp = xp.shape[2:]
    total = torch.zeros(x.shape[0], 1, hp, wp, device=x.device)
    count = torch.zeros_like(total)
    for r in tile_origins(hp, tile, stride):
        for c in tile_origins(wp, tile, stride):
            total[:, :, r : r + tile, c : c + tile] += fn(xp[:, :, r : r + tile, c : c + tile])
            count[:, :, r : r + tile, c : c + tile] += 1
    return (total / count)[:, :, :h, :w]


class PrithviSeg(nn.Module):
    def __init__(self, variant: str, pretrained: bool = True) -> None:
        super().__init__()
        from terratorch.registry import BACKBONE_REGISTRY

        self.backbone = BACKBONE_REGISTRY.build(
            VARIANTS[variant], pretrained=pretrained, num_frames=1, bands=BANDS
        )
        dim = int(self.backbone.embed_dim)
        self.head = nn.Sequential(
            nn.Conv2d(dim, 256, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear"),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear"),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear"),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear"),
            nn.Conv2d(32, 1, 1),
        )  # fmt: skip  (14 x 14 tokens -> 224 x 224)

    def _tile(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.backbone(x[:, :, None])[-1][:, 1:]  # drop the class token
        side = int(tokens.shape[1] ** 0.5)
        grid = tokens.transpose(1, 2).reshape(x.shape[0], -1, side, side)
        out: torch.Tensor = nn.functional.interpolate(
            self.head(grid), size=x.shape[-2:], mode="bilinear"
        )
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (b, 2 + 6, h, w) = [VV, VH, S2 x 6]; only the S2 channels are used."""
        return tile_forward(self._tile, x[:, 2:])
