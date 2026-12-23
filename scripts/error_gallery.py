"""Error gallery: the worst test chips of a trained model, with the S1 image, label and prediction.

Usage: uv run python scripts/error_gallery.py models/unet_late_hand_100.pt
Writes docs/assets/error_gallery_<run>.png and data/catalog/error_gallery_<run>.json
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


def main(checkpoint: Path, n: int = 6) -> None:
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
    scored = []
    for chip in chips:
        x, y = read_chip(DATA, chip, ck["bands"])
        xs, ys = ChipDataset([x], [y], norm)[0]
        with torch.no_grad():
            p = (model(xs[None])[0, 0] > 0).numpy()
        t, valid = ys.numpy() == 1, ys.numpy() >= 0
        tp, fp, fn = (p & t & valid).sum(), (p & ~t & valid).sum(), (~p & t & valid).sum()
        if t.sum() >= 2000:
            scored.append((float(tp / max(tp + fp + fn, 1)), chip, x, ys.numpy(), p,
                           int(fp), int(fn)))  # fmt: skip
    scored.sort(key=lambda r: r[0])
    worst = scored[:n]
    fig, ax = plt.subplots(n, 3, figsize=(7.5, 2.4 * n))
    for i, (iou, chip, x, y, p, _fp, _fn) in enumerate(worst):
        ax[i, 0].imshow(x[0], cmap="gray", vmin=-25, vmax=0)
        ax[i, 0].set_ylabel(f"{chip}\nIoU {iou:.2f}", fontsize=7)
        ax[i, 1].imshow(np.where(y < 0, np.nan, y), cmap="Blues", vmin=0, vmax=1)
        ax[i, 2].imshow(p, cmap="Blues", vmin=0, vmax=1)
        for j, t in enumerate(("S1 VV", "label", "prediction")):
            if i == 0:
                ax[i, j].set_title(t, fontsize=8)
            ax[i, j].set_xticks([])
            ax[i, j].set_yticks([])
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "assets" / f"error_gallery_{checkpoint.stem}.png", dpi=110)
    summary = [
        {"chip": c, "iou": round(i, 3), "false_pos_px": fp, "false_neg_px": fn}
        for i, c, _, _, _, fp, fn in worst
    ]
    out = ROOT / "data" / "catalog" / f"error_gallery_{checkpoint.stem}.json"
    out.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    for i, c, *_ in worst:
        print(c, round(i, 3))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
