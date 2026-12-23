"""Domain-shift experiment (Phase 5): how a model trained on other countries behaves on a new one,
and two cheap adaptations.

For each held-out country, and each checkpoint:
  source      : the model as trained, source-country normalisation statistics
  tt_norm     : test-time normalisation: mean/std recomputed from the target chips' own images
                (no labels needed)
  fewshot_k   : fine-tune on K labelled target chips, then score on the OTHER target chips
All three are scored on the same chips (the target chips that are not shots) so they are comparable.

Usage: uv run python scripts/domain_shift.py models/unet_s1_hand_100.pt [--shots 5]
Writes data/catalog/domain_shift_<run>.json
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from train_unet import DATA, ROOT, evaluate, seed_all  # noqa: E402

from agriflood.models.data import (  # noqa: E402
    ChipDataset,
    Norm,
    compute_norm,
    read_chip,
    split_chips,
    take_fraction,
)
from agriflood.models.losses import LOSSES  # noqa: E402
from agriflood.models.unet import FloodNet, drop_s2  # noqa: E402


def score(
    model: FloodNet, norm: Norm, xs: list[Any], ys: list[Any], country: str, device: str
) -> float | None:
    res = evaluate(model, ChipDataset(xs, ys, norm), [f"{country}_x"] * len(xs), device)["all"]
    return res.scores()["iou"]


def main(checkpoint: Path, shots: int, epochs: int, lr: float) -> None:
    cfg: dict[str, Any] = yaml.safe_load((ROOT / "config" / "train.yaml").read_text("utf-8"))
    seed_all(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(checkpoint, weights_only=True, map_location="cpu")
    source = Norm(tuple(ck["norm"]["mean"]), tuple(ck["norm"]["std"]))
    rows = json.loads(
        (ROOT / "data" / "catalog" / "sen1floods11_handlabeled_manifest.json").read_text("utf-8")
    )
    splits = split_chips(rows, cfg["split"])
    bands = ck["bands"]
    loss_fn = LOSSES[cfg["train"]["loss"]]

    def fresh() -> FloodNet:
        m = FloodNet(ck["kind"], len(bands), ck["encoder"], pretrained=False)
        m.load_state_dict(ck["state"])
        return m.to(device)

    out: dict[str, Any] = {"checkpoint": checkpoint.name, "shots": shots, "countries": {}}
    for country in cfg["split"]["test"]:
        chips = [c for c in splits["test"] if c.rsplit("_", 1)[0] == country]
        pairs = {c: read_chip(DATA, c, bands) for c in chips}
        shot_chips = take_fraction(chips, shots / len(chips), cfg["seed"])
        eval_chips = [c for c in chips if c not in shot_chips]
        ev_x = [pairs[c][0] for c in eval_chips]
        ev_y = [pairs[c][1] for c in eval_chips]

        base = fresh()
        tt = compute_norm([p[0] for p in pairs.values()])  # label-free: images only
        ft = fresh()
        sx, sy = [pairs[c][0] for c in shot_chips], [pairs[c][1] for c in shot_chips]
        train = ChipDataset(sx, sy, source, crop=cfg["data"]["crop"], seed=cfg["seed"])
        opt = torch.optim.AdamW(ft.parameters(), lr=lr, weight_decay=cfg["train"]["weight_decay"])
        for _ in range(epochs):
            ft.train()
            for i in range(0, len(train), 5):
                batch = [train[j] for j in range(i, min(i + 5, len(train)))]
                x = torch.stack([b[0] for b in batch]).to(device)
                y = torch.stack([b[1] for b in batch]).to(device)
                if ck["kind"] in ("early", "late"):
                    x = drop_s2(x, cfg["train"]["s2_dropout"])
                opt.zero_grad(set_to_none=True)
                loss_fn(ft(x), y).backward()
                opt.step()
        out["countries"][country] = {
            "n_shots": len(shot_chips), "n_eval_chips": len(eval_chips),
            "source": score(base, source, ev_x, ev_y, country, device),
            "tt_norm": score(base, tt, ev_x, ev_y, country, device),
            "fewshot": score(ft, source, ev_x, ev_y, country, device),
        }  # fmt: skip
        print(country, out["countries"][country], flush=True)
    path = ROOT / "data" / "catalog" / f"domain_shift_{checkpoint.stem}.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-4)
    a = ap.parse_args()
    main(a.checkpoint, a.shots, a.epochs, a.lr)
