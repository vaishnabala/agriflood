"""Domain-gap report: SAR backscatter statistics of the Sen1Floods11 chips (what the models were
trained on, GRD in dB from Earth Engine) vs the aligned Planetary Computer RTC scenes of our events.

Usage: uv run python scripts/domain_gap.py
Writes data/catalog/domain_gap.json
"""

import json
from pathlib import Path

import numpy as np

from agriflood.inference.sar_water import sample_db
from agriflood.models.data import read_chip

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "sen1floods11"


def stats(a: np.ndarray) -> dict[str, float]:
    p = np.percentile(a, [5, 25, 50, 75, 95])
    return {"mean": float(a.mean()), "p5": p[0], "p25": p[1], "p50": p[2], "p75": p[3],
            "p95": p[4], "n": int(a.size)}  # fmt: skip


def main() -> None:
    rows = json.loads(
        (ROOT / "data" / "catalog" / "sen1floods11_handlabeled_manifest.json").read_text("utf-8")
    )
    by: dict[str, list[str]] = {}
    for r in rows:
        by.setdefault(r["country"], []).append(r["chip"])
    out: dict[str, dict[str, dict[str, float]]] = {}
    for country, chips in sorted(by.items()):
        vv, vh = [], []
        for c in chips:
            x, _ = read_chip(DATA, c, ["B2"])
            for band, acc in ((0, vv), (1, vh)):
                v = x[band]
                acc.append(v[np.isfinite(v)][::7])
        out[f"sen1floods11/{country}"] = {
            "VV": stats(np.concatenate(vv)), "VH": stats(np.concatenate(vh))
        }  # fmt: skip
    for event in ("godavari_2022", "assam_2022"):
        for tif in sorted((ROOT / "data" / "interim" / "aligned" / event).glob("s1_*.tif")):
            out[f"{event}/{tif.stem}"] = {
                b: stats(sample_db(tif, 16, i)) for i, b in ((1, "VV"), (2, "VH"))
            }
    (ROOT / "data" / "catalog" / "domain_gap.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )
    for k, v in out.items():
        print(f"{k:55} VV p50 {v['VV']['p50']:6.1f} p5 {v['VV']['p5']:6.1f} | "
              f"VH p50 {v['VH']['p50']:6.1f} p5 {v['VH']['p5']:6.1f}")  # fmt: skip


if __name__ == "__main__":
    main()
