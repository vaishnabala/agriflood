"""Losses for imbalanced binary segmentation with ignored (-1) pixels."""

from __future__ import annotations

import torch
from torch.nn import functional as F  # noqa: N812 (PyTorch convention)


def dice_bce(logits: torch.Tensor, target: torch.Tensor, ignore: int = -1) -> torch.Tensor:
    """BCE + soft Dice over labelled pixels only. ``logits`` (b,1,h,w), ``target`` (b,h,w)."""
    valid = target != ignore
    if not valid.any():
        return logits.sum() * 0.0
    z, t = (
        logits[:, 0][valid].float(),
        target[valid].float(),
    )  # fp32: sums over 10^5+ px overflow fp16
    bce = F.binary_cross_entropy_with_logits(z, t)
    p = torch.sigmoid(z)
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    return bce + dice


def focal(
    logits: torch.Tensor, target: torch.Tensor, ignore: int = -1,
    gamma: float = 2.0, alpha: float = 0.75,
) -> torch.Tensor:  # fmt: skip
    """Focal loss (down-weights easy pixels); alpha is the weight of the water class."""
    valid = target != ignore
    if not valid.any():
        return logits.sum() * 0.0
    z, t = logits[:, 0][valid].float(), target[valid].float()
    bce = F.binary_cross_entropy_with_logits(z, t, reduction="none")
    pt = torch.exp(-bce)
    weight = alpha * t + (1 - alpha) * (1 - t)
    return (weight * (1 - pt) ** gamma * bce).mean()


LOSSES = {"dice_bce": dice_bce, "focal": focal}
