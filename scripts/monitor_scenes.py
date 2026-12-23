"""Run the drift check for the event scenes against the Sen1Floods11 reference.

Reads data/catalog/domain_gap.json (training chips and event scenes, VV percentiles) and writes
data/catalog/monitoring_report.json. Flags are for review, not proof of failure.
"""

from __future__ import annotations

import json
from pathlib import Path

from agriflood.monitoring.drift import drift_flags

CAT = Path("data/catalog")


def main() -> None:
    gap = json.loads((CAT / "domain_gap.json").read_text())
    train = [v["VV"] for k, v in gap.items() if k.startswith("sen1floods11/")]
    ref = {q: sum(t[q] for t in train) / len(train) for q in ("p5", "p50", "p95")}
    report = {"reference": {"source": "mean of Sen1Floods11 per-country VV percentiles", **ref}}
    for key, v in gap.items():
        if key.startswith("sen1floods11/"):
            continue
        scene = {q: v["VV"][q] for q in ("p5", "p50", "p95")}
        report[key] = {"VV": scene, "flags": drift_flags(scene, ref)}
    (CAT / "monitoring_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
