"""U-Net variants. Input channels are always [VV, VH, then S2 bands]."""

from __future__ import annotations

from typing import cast

import segmentation_models_pytorch as smp
import torch
from torch import nn

KINDS = ("s1", "s2", "early", "late")
N_S1 = 2


def _unet(channels: int, encoder: str, pretrained: bool) -> nn.Module:
    weights = "imagenet" if pretrained else None
    model: nn.Module = smp.Unet(encoder, encoder_weights=weights, in_channels=channels, classes=1)
    return model


class FloodNet(nn.Module):
    """``s1``/``s2``: one sensor. ``early``: stacked channels. ``late``: one U-Net per sensor,
    logits merged by a learned 1x1 convolution."""

    def __init__(self, kind: str, n_s2: int, encoder: str = "resnet18", pretrained: bool = True):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"unknown model kind {kind!r}")
        self.kind = kind
        if kind == "late":
            self.sar = _unet(N_S1, encoder, pretrained)
            self.optical = _unet(n_s2, encoder, pretrained)
            self.merge = nn.Conv2d(2, 1, kernel_size=1)
        else:
            channels = {"s1": N_S1, "s2": n_s2, "early": N_S1 + n_s2}[kind]
            self.net = _unet(channels, encoder, pretrained)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sar, optical = x[:, :N_S1], x[:, N_S1:]
        out: torch.Tensor
        if self.kind == "late":
            out = self.merge(torch.cat([self.sar(sar), self.optical(optical)], dim=1))
        else:
            out = self.net({"s1": sar, "s2": optical, "early": x}[self.kind])
        return cast(torch.Tensor, out)


def drop_s2(x: torch.Tensor, p: float) -> torch.Tensor:
    """Modality dropout: with probability p per sample, hide S2 (set to the training mean, 0)."""
    hide = torch.rand(x.shape[0], 1, 1, 1, device=x.device) < p
    out = x.clone()
    out[:, N_S1:] = torch.where(hide, torch.zeros_like(out[:, N_S1:]), out[:, N_S1:])
    return out
