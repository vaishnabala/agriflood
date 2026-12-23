"""Train and evaluate a flood U-Net on Sen1Floods11 with country-held-out splits.

Usage: uv run python scripts/train_unet.py --model s1|s2|early|late [--labels hand|weak]
       [--fraction 1.0] [--epochs N] [--name RUN]
Writes models/<run>.pt, data/catalog/runs/<run>.json and an MLflow run (sqlite in mlruns/).
Validation and test always use HAND labels.
"""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from agriflood.baselines.metrics import Counts, count
from agriflood.models.data import (
    LABEL_PRODUCTS,
    ChipDataset,
    Norm,
    compute_norm,
    read_chip,
    split_chips,
    take_fraction,
)
from agriflood.models.losses import LOSSES
from agriflood.models.unet import FloodNet, drop_s2

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "sen1floods11"


@torch.no_grad()
def evaluate(
    model: FloodNet,
    data: ChipDataset,
    chips: list[str],
    device: str,
    *,
    hide_s2: bool = False,
    amp: bool = False,
) -> dict[str, Counts]:
    """Pooled pixel counts, overall ('all') and per country."""
    model.eval()
    out: dict[str, Counts] = {"all": Counts()}
    for i, chip in enumerate(chips):
        x, y = data[i]
        x = x[None].to(device)
        if hide_s2:
            x = drop_s2(x, 1.0)
        with torch.autocast(device, enabled=amp and device == "cuda"):
            pred = (model(x)[0, 0] > 0).cpu().numpy()
        label = y.numpy()
        c = count(pred, label == 1, label >= 0)
        country = chip.rsplit("_", 1)[0]
        out["all"] += c
        out[country] = out.get(country, Counts()) + c
    return out


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        required=True,
        choices=["s1", "s2", "early", "late", "prithvi_tiny", "prithvi_100"],
    )
    ap.add_argument("--labels", default="hand", choices=[*LABEL_PRODUCTS, "both"])
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--accumulate", type=int)
    ap.add_argument("--name")
    args = ap.parse_args()
    cfg: dict[str, Any] = yaml.safe_load((ROOT / "config" / "train.yaml").read_text("utf-8"))
    tc, seed = cfg["train"], cfg["seed"]
    tc = {
        **tc,
        **{
            k: v for k, v in (("batch_size", args.batch_size), ("accumulate", args.accumulate)) if v
        },
    }
    epochs = args.epochs or tc["epochs"]
    name = args.name or f"unet_{args.model}_{args.labels}_{int(100 * args.fraction)}"
    seed_all(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rows = json.loads(
        (ROOT / "data" / "catalog" / "sen1floods11_handlabeled_manifest.json").read_text("utf-8")
    )
    splits = split_chips(rows, cfg["split"])
    train_chips = take_fraction(splits["train"], args.fraction, seed)
    bands = cfg["data"]["s2_bands"]

    def load(chips: list[str], product: str) -> tuple[list[np.ndarray], list[np.ndarray]]:
        pairs = [read_chip(DATA, c, bands, product) for c in chips]
        return [p[0] for p in pairs], [p[1] for p in pairs]

    if args.labels == "both":  # every train chip appears twice: once per label source
        (hx, hy), (wx, wy) = (load(train_chips, LABEL_PRODUCTS[k]) for k in ("hand", "weak"))
        tr_x, tr_y = hx + wx, hy + wy
    else:
        tr_x, tr_y = load(train_chips, LABEL_PRODUCTS[args.labels])
    norm: Norm = compute_norm(tr_x)
    is_prithvi = args.model.startswith("prithvi")
    crop = 224 if is_prithvi else cfg["data"]["crop"]  # Prithvi is built for 224 x 224 inputs
    train = ChipDataset(tr_x, tr_y, norm, crop=crop, seed=seed)
    evalsets = {s: ChipDataset(*load(splits[s], "LabelHand"), norm) for s in ("valid", "test")}
    loader = DataLoader(
        train, batch_size=tc["batch_size"], shuffle=True, drop_last=len(train) > tc["batch_size"],
        num_workers=tc["num_workers"],
    )  # fmt: skip
    if is_prithvi:
        from agriflood.models.prithvi import PrithviSeg

        model: Any = PrithviSeg(args.model).to(device)
        groups = [  # pretrained encoder learns slowly, the new head quickly
            {"params": model.backbone.parameters(), "lr": tc["lr"] * tc["backbone_lr_scale"]},
            {"params": model.head.parameters(), "lr": tc["lr"]},
        ]
        opt = torch.optim.AdamW(groups, weight_decay=tc["weight_decay"])
    else:
        model = FloodNet(
            args.model, len(bands), cfg["model"]["encoder"], cfg["model"]["pretrained"]
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    steps = math.ceil(len(loader) / tc["accumulate"]) * epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=steps
    )
    amp = bool(tc["amp"]) and device == "cuda"
    scaler = torch.amp.GradScaler(device, enabled=amp)
    loss_fn = LOSSES[tc["loss"]]
    ckpt = ROOT / "models" / f"{name}.pt"
    ckpt.parent.mkdir(exist_ok=True)

    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    (ROOT / "mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlruns' / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("agriflood-flood-segmentation")
    best, t0 = -1.0, time.time()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with mlflow.start_run(run_name=name):
        mlflow.log_params({**tc, **cfg["model"], "model": args.model, "labels": args.labels,
                           "fraction": args.fraction, "epochs": epochs,
                           "n_train": len(train_chips), "seed": seed})  # fmt: skip
        for epoch in range(epochs):
            model.train()
            total = 0.0
            opt.zero_grad(set_to_none=True)
            for step, (x, y) in enumerate(loader, start=1):
                x, y = x.to(device), y.to(device)
                if args.model in ("early", "late"):
                    x = drop_s2(x, tc["s2_dropout"])
                with torch.autocast(device, enabled=amp):
                    loss = loss_fn(model(x), y) / tc["accumulate"]
                scaler.scale(loss).backward()
                total += float(loss.detach()) * tc["accumulate"]
                if step % tc["accumulate"] == 0 or step == len(loader):
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
            val = evaluate(model, evalsets["valid"], splits["valid"], device, amp=amp)[
                "all"
            ].scores()["iou"]
            mlflow.log_metrics({"train_loss": total / len(loader), "val_iou": val or 0.0}, epoch)
            if (val or 0.0) > best:
                best = val or 0.0
                torch.save({"state": model.state_dict(), "norm": norm.__dict__, "kind": args.model,
                            "bands": bands, "encoder": cfg["model"]["encoder"]}, ckpt)  # fmt: skip
            print(f"epoch {epoch + 1}/{epochs} loss {total / len(loader):.3f} val_iou {val} "
                  f"t={time.time() - t0:.0f}s", flush=True)  # fmt: skip
        model.load_state_dict(torch.load(ckpt, weights_only=True)["state"])
        report: dict[str, Any] = {
            "run": name, "model": args.model, "labels": args.labels, "fraction": args.fraction,
            "epochs": epochs, "n_train": len(train_chips), "best_val_iou": best,
            "split": cfg["split"], "seed": seed, "train_seconds": round(time.time() - t0),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6)
            if device == "cuda" else None,
            "test": {k: v.scores() for k, v in
                     evaluate(model, evalsets["test"], splits["test"], device, amp=amp).items()},
        }  # fmt: skip
        if args.model in ("early", "late"):
            report["test_s2_missing"] = {
                k: v.scores() for k, v in evaluate(
                    model, evalsets["test"], splits["test"], device, hide_s2=True, amp=amp).items()
            }  # fmt: skip
        mlflow.log_metric("test_iou", report["test"]["all"]["iou"] or 0.0)
    runs = ROOT / "data" / "catalog" / "runs"
    runs.mkdir(exist_ok=True)
    (runs / f"{name}.json").write_text(
        json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("test IoU", {k: v["iou"] for k, v in report["test"].items()})


if __name__ == "__main__":
    main()
