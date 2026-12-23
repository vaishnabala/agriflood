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
from agriflood.models.export import export_onnx, quantise, session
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


def test_onnx_export_matches_pytorch_and_quantises(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = FloodNet("s1", n_s2=6, pretrained=False).eval()
    fp32 = export_onnx(model, 8, tmp_path / "m.onnx", size=64)
    x = np.random.default_rng(0).random((2, 8, 64, 64)).astype(np.float32)
    with torch.no_grad():
        want = model(torch.from_numpy(x)).numpy()
    assert np.allclose(session(fp32)(x), want, atol=1e-3)
    int8 = quantise(fp32, tmp_path / "m.int8.onnx")
    assert session(int8)(x).shape == want.shape
    assert int8.stat().st_size < 0.5 * fp32.stat().st_size


@pytest.mark.gpu
@pytest.mark.parametrize("name", list(LOSSES))
def test_loss_is_finite_for_half_precision_logits_over_many_pixels(name: str) -> None:
    # 8 x 256 x 256 pixels of probability ~1 sum to > 65504, the fp16 maximum (CUDA half sums
    # come back as fp16, so the Dice denominator overflowed to inf and the loss became NaN)
    logits = torch.full((8, 1, 256, 256), 8.0, dtype=torch.float16, device="cuda")
    target = torch.ones((8, 256, 256), dtype=torch.long, device="cuda")
    assert torch.isfinite(LOSSES[name](logits, target))


def test_dice_is_correct_when_probabilities_sum_past_fp16_range() -> None:
    logits = torch.full((8, 1, 256, 256), 12.0, dtype=torch.float16)  # all confident water
    target = torch.ones((8, 256, 256), dtype=torch.long)
    assert float(LOSSES["dice_bce"](logits, target)) < 0.01  # near-perfect prediction
