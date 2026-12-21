"""Upload built COGs (data/interim/{cogs,aligned,results}) to MinIO, validating each first.

Usage: uv run python scripts/upload_cogs.py [event_key ...]
Idempotent: unchanged objects (same key and size) are skipped.
Writes data/catalog/cog_objects.json (keys, sizes, s3 URIs).
"""

import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from agriflood.data.cog import assert_cog
from agriflood.data.storage import BUCKET, ensure_bucket, make_client, s3_uri, upload_file

ROOT = Path(__file__).resolve().parents[1]


def main(keys: list[str]) -> None:
    load_dotenv(ROOT / ".env")
    client = make_client()
    ensure_bucket(client)
    interim = ROOT / "data" / "interim"
    objects = []
    # (local root, key prefix): static clips, aligned scenes/layers, flood results
    for base, prefix in (("cogs", "cogs"), ("aligned", "aligned"), ("results", "results")):
        for tif in sorted((interim / base).rglob("*.tif")):
            rel = tif.relative_to(interim / base)
            if keys and rel.parts[0] not in keys:
                continue
            assert_cog(tif)
            key = f"{prefix}/{rel.as_posix()}"
            uploaded = upload_file(client, tif, key)
            objects.append(
                {"key": key, "bytes": tif.stat().st_size, "uri": s3_uri(key), "uploaded": uploaded}
            )
            print(("uploaded" if uploaded else "unchanged"), s3_uri(key), flush=True)
    path = ROOT / "data" / "catalog" / "cog_objects.json"
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    merged = {o["key"]: {k: v for k, v in o.items() if k != "uploaded"} for o in existing}
    merged.update({o["key"]: {k: v for k, v in o.items() if k != "uploaded"} for o in objects})
    path.write_text(
        json.dumps(sorted(merged.values(), key=lambda o: o["key"]), indent=1) + "\n",
        encoding="utf-8",
    )
    print("bucket", BUCKET, "objects", len(merged))


if __name__ == "__main__":
    main(sys.argv[1:])
