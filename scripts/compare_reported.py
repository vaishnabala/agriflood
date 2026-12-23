"""State-level comparison of our impact tables with opened reported figures."""

from __future__ import annotations

import json
from pathlib import Path

from agriflood.analytics.reported import compare_to_report

CAT = Path("data/catalog")
CASES = {
    "assam_2022": (
        "assam_sitrep1_2022-06-20",
        ["Barpeta", "Nalbari", "Nagaon", "Morigaon", "Kamrup", "Darrang"],
    ),
    "godavari_2022": ("ap_telangana_sitrep1_2022-07-19", ["East Godavari", "West Godavari"]),
}


def main() -> None:
    rep = {s["id"]: s for s in json.loads((CAT / "reported_figures.json").read_text())["sources"]}
    out: dict[str, object] = {}
    for event, (src, names) in CASES.items():
        impact = json.loads((CAT / f"{event}_impact_otsu.json").read_text())["impact"]["ADM2"]
        res = compare_to_report(impact, names, rep[src]["crop_area_affected_ha"])
        res["source"] = src
        out[event] = res
        print(event, res)
    (CAT / "reported_comparison.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
