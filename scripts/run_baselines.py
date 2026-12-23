"""Phase 3: Otsu, index thresholds and random forest on Sen1Floods11 hand-labelled chips.

Usage: uv run python scripts/run_baselines.py [--no-loco]
Writes data/catalog/baselines_sen1floods11.json. Scores pool pixel counts over chips.
Protocol: global threshold and RF are fit on the official TRAIN split only; scored on the official
TEST split and on the held-out Bolivia set. --loco adds leave-one-country-out RF (no spatial leak).
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.ensemble import RandomForestClassifier

from agriflood.baselines.chips import FEATURE_SETS, Chip, load_chip
from agriflood.baselines.metrics import Counts, count
from agriflood.baselines.otsu import best_global_threshold, chip_threshold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "sen1floods11"
OUT = ROOT / "data" / "catalog" / "baselines_sen1floods11.json"
EDGES = np.linspace(-40.0, 10.0, 501)


def sample(chip: Chip, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Up to n labelled pixels, water and land balanced where the chip has both."""
    picked = []
    for mask in (chip.valid & chip.water, chip.valid & ~chip.water):
        idx = np.flatnonzero(mask)
        picked.append(rng.choice(idx, size=min(n // 2, idx.size), replace=False))
    where = np.concatenate(picked)
    x = np.stack([chip.features[f].ravel()[where] for f in FEATURE_SETS["s1s2"]], axis=1)
    return x, chip.water.ravel()[where]


def columns(name: str) -> list[int]:
    return [FEATURE_SETS["s1s2"].index(f) for f in FEATURE_SETS[name]]


def fit_rf(x: np.ndarray, y: np.ndarray, cfg: dict[str, Any], seed: int) -> Any:
    model = RandomForestClassifier(
        n_estimators=cfg["n_estimators"], min_samples_leaf=cfg["min_samples_leaf"],
        max_depth=cfg["max_depth"], max_samples=0.5, n_jobs=4, random_state=seed,
    )  # fmt: skip
    return model.fit(x, y)


def rf_predict(model: Any, chip: Chip, name: str) -> np.ndarray:
    pred = np.zeros(chip.water.shape, bool)
    if chip.valid.any():
        pred[chip.valid] = model.predict(chip.matrix(FEATURE_SETS[name], chip.valid)).astype(bool)
    return pred


def main(loco: bool) -> None:
    cfg = yaml.safe_load((ROOT / "config" / "baselines.yaml").read_text(encoding="utf-8"))
    seed, lee = cfg["seed"], cfg["otsu"]["lee_size"]
    rng = np.random.default_rng(seed)
    rows = json.loads(
        (ROOT / "data" / "catalog" / "sen1floods11_handlabeled_manifest.json").read_text("utf-8")
    )
    load = lambda r: load_chip(DATA, r["chip"], lee_size=lee, jrc_value=cfg["jrc_permanent_value"])  # noqa: E731

    t0 = time.time()
    hists = {p: [np.zeros(500, np.int64), np.zeros(500, np.int64)] for p in ("vv_db", "vh_db")}
    samples: list[tuple[str, np.ndarray, np.ndarray]] = []  # (country, x, y) from TRAIN
    pool: list[tuple[str, np.ndarray, np.ndarray]] = []  # all non-Bolivia chips, for LOCO
    for r in rows:
        if r["split"] == "bolivia":
            continue
        chip = load(r)
        x, y = sample(chip, cfg["rf"]["pixels_per_chip"], rng)
        pool.append((r["country"], x, y))
        if r["split"] == "train":
            samples.append((r["country"], x, y))
            for pol, (wh, lh) in hists.items():
                v = chip.features[pol]
                wh += np.histogram(v[chip.valid & chip.water], EDGES)[0]
                lh += np.histogram(v[chip.valid & ~chip.water], EDGES)[0]
    global_t = {p: best_global_threshold(h[0], h[1], EDGES) for p, h in hists.items()}
    x = np.concatenate([s[1] for s in samples])
    y = np.concatenate([s[2] for s in samples])
    print(f"global thresholds {global_t}; RF training rows {len(y)}; {time.time() - t0:.0f}s")
    models = {n: fit_rf(x[:, columns(n)], y, cfg["rf"], seed) for n in FEATURE_SETS}
    print(f"RF fitted {time.time() - t0:.0f}s", flush=True)

    bounds = {"vv_db": cfg["otsu"]["vv_bounds_db"], "vh_db": cfg["otsu"]["vh_bounds_db"]}
    # results[method][group][variant]; variant "flood" drops JRC permanent water from scoring
    results: dict[str, dict[str, dict[str, Counts]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(Counts))
    )
    otsu_used: dict[str, int] = defaultdict(int)

    def add(method: str, groups: list[str], pred: np.ndarray, chip: Chip) -> None:
        for variant, valid in (("all_water", chip.valid), ("flood", chip.valid & ~chip.permanent)):
            c = count(pred, chip.water, valid)
            for g in groups:
                results[method][g][variant] += c

    for r in rows:
        if r["split"] not in ("test", "bolivia"):
            continue
        chip = load(r)
        groups = [r["split"]] + ([f"test/{r['country']}"] if r["split"] == "test" else [])
        for pol in ("vv_db", "vh_db"):
            v = np.where(chip.valid, chip.features[pol], np.nan)
            t, used = chip_threshold(v, tuple(bounds[pol]), global_t[pol])
            otsu_used[pol] += used
            add(f"otsu_{pol[:2]}", groups, chip.features[pol] < t, chip)
            add(f"global_{pol[:2]}", groups, chip.features[pol] < global_t[pol], chip)
        add("ndwi>0", groups, chip.features["ndwi"] > 0, chip)
        add("mndwi>0", groups, chip.features["mndwi"] > 0, chip)
        for name, model in models.items():
            add(f"rf_{name}", groups, rf_predict(model, chip, name), chip)

    def save(stage: str) -> dict[str, Any]:
        report = {
            "config": cfg,
            "stage": stage,
            "global_thresholds_db": global_t,
            "rf_training_rows": int(len(y)),
            "otsu_per_chip_used": dict(otsu_used),
            "results": {
                m: {g: {v: c.scores() for v, c in vs.items()} for g, vs in gs.items()}
                for m, gs in results.items()
            },
            "runtime_s": round(time.time() - t0),
        }
        tmp = OUT.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(OUT)
        return report

    save("test_and_bolivia")
    print(f"test + Bolivia scored and saved {time.time() - t0:.0f}s", flush=True)

    if loco:
        for country in sorted({c for c, _, _ in pool}):
            xt = np.concatenate([p[1] for p in pool if p[0] != country])
            yt = np.concatenate([p[2] for p in pool if p[0] != country])
            for name in FEATURE_SETS:
                model = fit_rf(xt[:, columns(name)], yt, cfg["rf"], seed)
                for r in rows:
                    if r["country"] == country and r["split"] != "bolivia":
                        chip = load(r)
                        add(f"rf_{name}_loco", ["loco", f"loco/{country}"],
                            rf_predict(model, chip, name), chip)  # fmt: skip
            save(f"loco_through_{country}")
            print(f"  LOCO {country} done and saved {time.time() - t0:.0f}s", flush=True)

    report = save("complete")
    for m, gs in report["results"].items():
        line = {g: gs[g]["all_water"]["iou"] for g in ("test", "bolivia", "loco") if g in gs}
        print(f"{m:14s} {line}")


if __name__ == "__main__":
    main("--no-loco" not in sys.argv)
