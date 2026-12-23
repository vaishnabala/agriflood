"""Baselines under the SAME protocol as the U-Nets: fit on the train countries in
config/train.yaml, score every chip of the held-out test countries (all chips, not only the
official test split). Writes data/catalog/baselines_heldout.json."""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import run_baselines as rb  # noqa: E402

from agriflood.baselines.chips import FEATURE_SETS  # noqa: E402
from agriflood.baselines.metrics import Counts  # noqa: E402
from agriflood.baselines.otsu import best_global_threshold, chip_threshold  # noqa: E402
from agriflood.models.data import split_chips  # noqa: E402

ROOT = rb.ROOT


def main() -> None:
    t0 = time.time()
    bcfg = yaml.safe_load((ROOT / "config" / "baselines.yaml").read_text("utf-8"))
    tcfg = yaml.safe_load((ROOT / "config" / "train.yaml").read_text("utf-8"))
    rows = json.loads(
        (ROOT / "data" / "catalog" / "sen1floods11_handlabeled_manifest.json").read_text("utf-8")
    )
    splits = split_chips(rows, tcfg["split"])
    rng = np.random.default_rng(bcfg["seed"])
    lee, jrc = bcfg["otsu"]["lee_size"], bcfg["jrc_permanent_value"]
    load = lambda name: rb.load_chip(rb.DATA, name, lee_size=lee, jrc_value=jrc)  # noqa: E731

    hists = {p: [np.zeros(500, np.int64), np.zeros(500, np.int64)] for p in ("vv_db", "vh_db")}
    xs, ys = [], []
    for name in splits["train"]:
        chip = load(name)
        x, y = rb.sample(chip, bcfg["rf"]["pixels_per_chip"], rng)
        xs.append(x), ys.append(y)
        for pol, (wh, lh) in hists.items():
            v = chip.features[pol]
            wh += np.histogram(v[chip.valid & chip.water], rb.EDGES)[0]
            lh += np.histogram(v[chip.valid & ~chip.water], rb.EDGES)[0]
    thr = {p: best_global_threshold(h[0], h[1], rb.EDGES) for p, h in hists.items()}
    x, y = np.concatenate(xs), np.concatenate(ys)
    models = {n: rb.fit_rf(x[:, rb.columns(n)], y, bcfg["rf"], bcfg["seed"]) for n in FEATURE_SETS}
    print(f"fitted on {len(splits['train'])} train chips, {len(y)} pixels, {time.time() - t0:.0f}s")

    res: dict[str, dict[str, Counts]] = defaultdict(lambda: defaultdict(Counts))
    bounds = {"vv_db": bcfg["otsu"]["vv_bounds_db"], "vh_db": bcfg["otsu"]["vh_bounds_db"]}
    for name in splits["test"]:
        chip = load(name)
        country = name.rsplit("_", 1)[0]
        preds = {}
        for pol in ("vv_db", "vh_db"):
            v = np.where(chip.valid, chip.features[pol], np.nan)
            t, _ = chip_threshold(v, tuple(bounds[pol]), thr[pol])
            preds[f"otsu_{pol[:2]}"] = chip.features[pol] < t
            preds[f"global_{pol[:2]}"] = chip.features[pol] < thr[pol]
        preds["ndwi>0"], preds["mndwi>0"] = chip.features["ndwi"] > 0, chip.features["mndwi"] > 0
        for n, m in models.items():
            preds[f"rf_{n}"] = rb.rf_predict(m, chip, n)
        for method, pred in preds.items():
            c = rb.count(pred, chip.water, chip.valid)
            res[method]["all"] += c
            res[method][country] += c
    report = {
        "train_countries": tcfg["split"]["train"], "test_countries": tcfg["split"]["test"],
        "n_test_chips": len(splits["test"]), "global_thresholds_db": thr,
        "results": {m: {g: c.scores() for g, c in gs.items()} for m, gs in res.items()},
        "runtime_s": round(time.time() - t0),
    }  # fmt: skip
    (ROOT / "data" / "catalog" / "baselines_heldout.json").write_text(
        json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    for m, gs in sorted(report["results"].items()):
        print(f"{m:12s} IoU all {gs['all']['iou']}")


if __name__ == "__main__":
    main()
