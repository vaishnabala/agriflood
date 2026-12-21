"""Export a trained checkpoint to ONNX, quantise, and compare size, CPU latency and test IoU.

Usage: uv run python scripts/export_model.py models/<run>.pt
Writes data/catalog/export_<run>.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from agriflood.baselines.metrics import Counts, count
from agriflood.models.data import ChipDataset, Norm, read_chip, split_chips
from agriflood.models.export import export_onnx, latency_ms, quantise, session
from agriflood.models.unet import FloodNet

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "sen1floods11"


def main(checkpoint: Path) -> None:
    cfg = yaml.safe_load((ROOT / "config" / "train.yaml").read_text("utf-8"))
    ck = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model = FloodNet(ck["kind"], len(ck["bands"]), ck["encoder"], pretrained=False)
    model.load_state_dict(ck["state"])
    channels = 2 + len(ck["bands"])
    fp32 = export_onnx(model, channels, ROOT / "models" / f"{checkpoint.stem}.onnx", size=512)
    int8 = quantise(fp32, fp32.with_suffix(".int8.onnx"))

    rows = json.loads(
        (ROOT / "data" / "catalog" / "sen1floods11_handlabeled_manifest.json").read_text("utf-8")
    )
    chips = split_chips(rows, cfg["split"])["test"]
    pairs = [read_chip(DATA, c, ck["bands"]) for c in chips]
    data = ChipDataset([p[0] for p in pairs], [p[1] for p in pairs], Norm(**ck["norm"]))
    report: dict[str, object] = {"checkpoint": checkpoint.name, "n_test_chips": len(chips)}
    for name, path in (("fp32", fp32), ("int8", int8)):
        run = session(path)
        total = Counts()
        for i in range(len(data)):
            x, y = data[i]
            pred = run(x[None].numpy())[0, 0] > 0
            total += count(pred, y.numpy() == 1, y.numpy() >= 0)
        report[name] = {
            "size_mb": round(path.stat().st_size / 1e6, 2),
            "cpu_latency_ms_per_512_chip": round(
                latency_ms(run, np.zeros((1, channels, 512, 512), np.float32), 10), 1
            ),
            "test_iou": total.scores()["iou"],
        }
    out = ROOT / "data" / "catalog" / f"export_{checkpoint.stem}.json"
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
