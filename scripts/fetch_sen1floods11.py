"""Download the Sen1Floods11 hand-labelled split, verify MD5s, validate chips, write manifest.

Usage: uv run python scripts/fetch_sen1floods11.py [--skip-download]
Raw data goes to data/raw/sen1floods11 (git-ignored); the manifest to data/catalog (committed).
"""

import json
import os
import sys
import time
from pathlib import Path

from agriflood.data.sen1floods11 import build_manifest, download_handlabeled, write_manifest

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "sen1floods11"


def main(skip_download: bool) -> None:
    prov: dict[str, object] = {}
    if not skip_download:
        t0 = time.time()
        prov = download_handlabeled(RAW, workers=int(os.environ.get("S1F_WORKERS", "4")))
        prov["download_seconds"] = round(time.time() - t0, 1)
        print("downloaded", prov, flush=True)
    rows = build_manifest(RAW)
    write_manifest(rows, ROOT / "data" / "catalog" / "sen1floods11_handlabeled_manifest.json")
    by_split: dict[str, int] = {}
    for r in rows:
        by_split[r["split"]] = by_split.get(r["split"], 0) + 1
    print("chips per split", by_split, flush=True)
    if prov:
        (ROOT / "data" / "catalog" / "sen1floods11_provenance.json").write_text(
            json.dumps(prov, indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main("--skip-download" in sys.argv)
