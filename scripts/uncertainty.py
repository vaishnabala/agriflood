"""Calibration and uncertainty of a trained model on the held-out test chips.

Usage: uv run python scripts/uncertainty.py models/unet_late_hand_100.pt
Writes data/catalog/uncertainty_<run>.json and docs/assets/uncertainty_<run>.png.
Probabilities are sigmoid(logit) from one deterministic forward pass; no ensembling.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from agriflood.models.data import ChipDataset, Norm, read_chip, split_chips  # noqa: E402
from agriflood.models.unet import FloodNet  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "sen1floods11"
BINS = np.linspace(0.0, 1.0, 11)


def main(checkpoint: Path) -> None:
    cfg = yaml.safe_load((ROOT / "config" / "train.yaml").read_text("utf-8"))
    ck = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model = FloodNet(ck["kind"], len(ck["bands"]), ck["encoder"], pretrained=False)
    model.load_state_dict(ck["state"])
    model.eval()
    norm = Norm(tuple(ck["norm"]["mean"]), tuple(ck["norm"]["std"]))
    rows = json.loads(
        (ROOT / "data" / "catalog" / "sen1floods11_handlabeled_manifest.json").read_text("utf-8")
    )
    chips = split_chips(rows, cfg["split"])["test"]
    probs, labels, ent_by_chip = [], [], []
    for chip in chips:
        x, y = read_chip(DATA, chip, ck["bands"])
        xs, ys = ChipDataset([x], [y], norm)[0]
        with torch.no_grad():
            p = torch.sigmoid(model(xs[None])[0, 0]).numpy()
        yy = ys.numpy()
        valid = yy >= 0
        probs.append(p[valid])
        labels.append(yy[valid])
        e = -(p * np.log(p + 1e-9) + (1 - p) * np.log(1 - p + 1e-9)) / np.log(2)
        ent_by_chip.append((chip, float(e[valid].mean()), p, yy, e))
    p_all, y_all = np.concatenate(probs), np.concatenate(labels)
    idx = np.clip(np.digitize(p_all, BINS) - 1, 0, 9)
    ece, table = 0.0, []
    for b in range(10):
        m = idx == b
        if m.sum() == 0:
            continue
        conf, acc = float(p_all[m].mean()), float(y_all[m].mean())
        ece += m.mean() * abs(conf - acc)
        table.append({"bin": f"{BINS[b]:.1f}-{BINS[b + 1]:.1f}", "n": int(m.sum()),
                      "mean_prob": round(conf, 4), "frac_water": round(acc, 4)})  # fmt: skip
    pred = p_all > 0.5
    wrong = pred != (y_all == 1)
    ent_all = -(p_all * np.log(p_all + 1e-9) + (1 - p_all) * np.log(1 - p_all + 1e-9)) / np.log(2)
    out = {
        "model": checkpoint.stem, "chips": len(chips), "valid_pixels": int(len(y_all)),
        "ece": round(float(ece), 4),
        "brier": round(float(((p_all - y_all) ** 2).mean()), 4),
        "mean_entropy_bits_correct": round(float(ent_all[~wrong].mean()), 4),
        "mean_entropy_bits_wrong": round(float(ent_all[wrong].mean()), 4),
        "pixel_error_rate": round(float(wrong.mean()), 4),
        "reliability": table,
    }  # fmt: skip
    (ROOT / "data" / "catalog" / f"uncertainty_{checkpoint.stem}.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in out.items() if k != "reliability"}, indent=1))
    top = sorted(ent_by_chip, key=lambda r: -r[1])[:3]
    fig, ax = plt.subplots(3, 3, figsize=(7.5, 7))
    for i, (chip, me, p, yy, e) in enumerate(top):
        ax[i, 0].imshow(np.where(yy < 0, np.nan, yy), cmap="Blues", vmin=0, vmax=1)
        ax[i, 0].set_ylabel(f"{chip}\nmean H {me:.2f} bit", fontsize=7)
        ax[i, 1].imshow(p, cmap="Blues", vmin=0, vmax=1)
        ax[i, 2].imshow(e, cmap="magma", vmin=0, vmax=1)
        for j, t in enumerate(("label", "probability", "entropy (bits)")):
            if i == 0:
                ax[i, j].set_title(t, fontsize=8)
            ax[i, j].set_xticks([])
            ax[i, j].set_yticks([])
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "assets" / f"uncertainty_{checkpoint.stem}.png", dpi=110)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
