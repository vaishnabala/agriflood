import json
from pathlib import Path

import numpy as np
import pytest
import torch

from agriflood.models.data import (
    ChipDataset,
    Norm,
    compute_norm,
    split_chips,
    take_fraction,
)
from agriflood.models.losses import LOSSES
from agriflood.models.unet import FloodNet, drop_s2

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("kind", ["s1", "s2", "early", "late"])
def test_forward_shapes(kind: str) -> None:
    model = FloodNet(kind, n_s2=6, pretrained=False).eval()
    assert model(torch.zeros(2, 8, 64, 64)).shape == (2, 1, 64, 64)


@pytest.mark.parametrize("name", list(LOSSES))
def test_loss_ignores_unlabelled_pixels(name: str) -> None:
    logits = torch.zeros(1, 1, 4, 4)
    target = torch.zeros(1, 4, 4, dtype=torch.long)
    target[0, 0] = -1
    base = LOSSES[name](logits, target)
    logits[0, 0, 0] = 50.0  # only ignored pixels change
    assert torch.isclose(LOSSES[name](logits, target), base)
    assert LOSSES[name](logits, torch.full((1, 4, 4), -1)) == 0


def test_dataset_keeps_image_and_mask_aligned() -> None:
    y = np.random.default_rng(0).integers(0, 2, (64, 64)).astype(np.int8)
    x = np.stack([y.astype(np.float32)] * 8)
    ds = ChipDataset([x], [y], Norm((0.0,) * 8, (1.0,) * 8), crop=32, seed=1)
    for _ in range(8):
        xi, yi = ds[0]
        assert xi.shape == (8, 32, 32) and torch.equal(xi[0].long(), yi)


def test_norm_ignores_missing() -> None:
    x = np.full((2, 16, 16), 3.0, np.float32)
    x[:, 0, 0] = np.nan
    assert compute_norm([x], step=1).mean == (3.0, 3.0)


def test_drop_s2_keeps_sar() -> None:
    x = torch.ones(3, 8, 4, 4)
    out = drop_s2(x, 1.0)
    assert out[:, :2].eq(1).all() and out[:, 2:].eq(0).all()


def test_configured_split_has_no_country_overlap_and_covers_data() -> None:
    import yaml

    cfg = yaml.safe_load((ROOT / "config" / "train.yaml").read_text("utf-8"))
    rows = json.loads(
        (ROOT / "data" / "catalog" / "sen1floods11_handlabeled_manifest.json").read_text("utf-8")
    )
    splits = split_chips(rows, cfg["split"])
    countries = [{c.rsplit("_", 1)[0] for c in v} for v in splits.values()]
    assert not countries[0] & countries[1] and not countries[0] & countries[2]
    assert sum(len(v) for v in splits.values()) == len(rows)


def test_fractions_are_nested() -> None:
    chips = [f"a_{i}" for i in range(100)]
    assert set(take_fraction(chips, 0.1, 1)) <= set(take_fraction(chips, 0.25, 1))
