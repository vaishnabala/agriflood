"""Align Sentinel-1 RTC pre-flood and flood groups to the event grid -> int16 dB COGs.

Usage: uv run python scripts/align_s1.py <event_key> [--limit-groups N]
Output: data/interim/aligned/<event>/s1_<date>_o<orbit>_<state>.tif (2 bands: vv_db, vh_db; 0.01 dB)
        data/catalog/<event>_aligned_s1.json (groups, coverage, item IDs, same-orbit pairs)
Groups covering less than s1.min_district_coverage of the district area are skipped (recorded).
Idempotent: existing outputs are skipped.
"""

import json
import sys
import time
from pathlib import Path
from typing import Any

import planetary_computer as pc
from dotenv import load_dotenv
from pystac_client import Client
from rasterio.windows import Window
from shapely.geometry import shape
from shapely.ops import unary_union

from agriflood.core.config import load_events
from agriflood.core.preprocess_config import load_preprocess
from agriflood.core.scratch import configure_scratch
from agriflood.data.boundaries import event_aoi, load_boundaries
from agriflood.data.cog import assert_cog, cog_summary
from agriflood.data.stac import STAC_API
from agriflood.preprocess.align import event_geobox, slices, to_crs, write_cog_windows
from agriflood.preprocess.remote import configure_http, with_retries
from agriflood.preprocess.s1 import (
    footprint_coverage,
    group_scenes,
    load_s1_group,
    pair_pre_flood,
    s1_int16_lazy,
)

ROOT = Path(__file__).resolve().parents[1]


def main(event_key: str, limit: int | None, only: set[str] | None = None) -> None:
    load_dotenv(ROOT / ".env")
    configure_scratch()
    configure_http()
    pre = load_preprocess()
    ev = load_events().events[event_key]
    gdf = load_boundaries(ROOT / "data" / "raw" / "boundaries" / "IND-ADM2_simplified.geojson")
    _, sel = event_aoi(ev, gdf)
    assert sel is not None, "event must be defined by districts"
    crs = pre.grid.crs[event_key]
    union = sel.geometry.union_all()
    geobox = event_geobox(union, crs, pre.grid.resolution_m)
    mask = to_crs(union, "EPSG:4326", crs)
    mpx = geobox.width * geobox.height / 1e6
    print(f"{event_key}: grid {geobox.width}x{geobox.height} px in {crs} ({mpx:.0f} Mpx)")

    cat = json.loads((ROOT / "data" / "catalog" / f"{event_key}.json").read_text(encoding="utf-8"))
    pre_ids = {r["id"] for r in cat["searches"]["s1_pre"]["items"]}
    records = cat["searches"]["s1_pre"]["items"] + cat["searches"]["s1_flood"]["items"]
    groups = group_scenes(records)
    client = Client.open(STAC_API)
    out_dir = ROOT / "data" / "interim" / "aligned" / event_key
    wanted = set(pre.s1.selected_groups.get(event_key, []))
    seen = {f"{d}_o{o}" for d, o, _ in groups}
    assert wanted <= seen, f"selected_groups not found in the catalog: {sorted(wanted - seen)}"
    results: list[dict[str, Any]] = []
    usable: dict[str, list[tuple[str, int, str]]] = {"pre": [], "flood": []}
    for n, ((date, orbit, state), ids) in enumerate(groups.items()):
        if limit is not None and n >= limit:
            break
        if wanted and f"{date}_o{orbit}" not in wanted:
            continue
        if only and f"{date}_o{orbit}" not in only:
            continue
        phase = "pre" if ids[0] in pre_ids else "flood"
        items = list(client.search(collections=["sentinel-1-rtc"], ids=ids).items())
        assert len(items) == len(ids), f"STAC returned {len(items)} of {len(ids)} items"
        feet = [to_crs(shape(i.geometry), "EPSG:4326", crs) for i in items]
        cov = footprint_coverage(feet, mask)
        rec: dict[str, Any] = {
            "date": date, "orbit": orbit, "state": state, "phase": phase, "items": ids,
            "district_coverage": round(cov, 4),
        }  # fmt: skip
        if cov < pre.s1.min_district_coverage:
            rec["skipped"] = f"covers {100 * cov:.1f}% of district area (< threshold)"
            print(f"  skip {date} o{orbit} {state}: {rec['skipped']}", flush=True)
            results.append(rec)
            continue
        out = out_dir / f"s1_{date}_o{orbit}_{state}.tif"
        t0 = time.time()
        if not out.exists():

            def read(w: Window, items: list[Any] = items) -> Any:
                rs, cs = slices(w)

                def once() -> Any:  # sign inside: tokens expire during long runs
                    lin = load_s1_group([pc.sign(i) for i in items], geobox[rs, cs], chunk=512)
                    q = s1_int16_lazy(
                        lin, min_linear=pre.s1.min_linear, scale=pre.s1.db_scale,
                        nodata_out=pre.s1.nodata_int16,
                    )  # fmt: skip
                    return q.compute(scheduler="threads", num_workers=pre.compute.io_workers)

                return with_retries(once)

            write_cog_windows(
                read, geobox, out, bands=2, dtype="int16", nodata=pre.s1.nodata_int16,
                kind="continuous", mask_geom=mask, valid_geom=mask.intersection(unary_union(feet)),
                window=pre.compute.chunk_px, descriptions=("vv_db", "vh_db"),
                progress=lambda n, tot, done, t0=t0: print(
                    f"    window {n}/{tot} (computed {done}) t={time.time() - t0:.0f}s", flush=True
                ),
            )  # fmt: skip
            assert_cog(out)
        mb = out.stat().st_size / 1e6
        print(f"  {out.name}: {len(ids)} frames, cov {100 * cov:.1f}%, "
              f"{time.time() - t0:.0f}s, {mb:.0f} MB", flush=True)  # fmt: skip
        rec["cog"] = cog_summary(out)
        usable[phase].append((date, orbit, state))
        results.append(rec)
    cat_path = ROOT / "data" / "catalog" / f"{event_key}_aligned_s1.json"
    if cat_path.exists():  # keep groups aligned by earlier runs (--only)
        done_now = {(g["date"], g["orbit"], g["state"]) for g in results}
        old = json.loads(cat_path.read_text(encoding="utf-8"))["groups"]
        results = [g for g in old if (g["date"], g["orbit"], g["state"]) not in done_now] + results
    usable = {"pre": [], "flood": []}
    for g in results:
        if "cog" in g:
            usable[g["phase"]].append((g["date"], g["orbit"], g["state"]))
    pairs = [
        {"pre": list(p), "flood": list(f)}
        for p, f in pair_pre_flood(usable["pre"], usable["flood"])
    ]
    cat_path.write_text(
        json.dumps(
            {"event": event_key, "crs": crs, "groups": results, "same_orbit_pairs": pairs},
            indent=1,
            sort_keys=True,
        )  # fmt: skip
        + "\n",
        encoding="utf-8",
    )
    print("same-orbit pairs:", pairs)


if __name__ == "__main__":
    args = sys.argv[1:]
    lim = int(args[args.index("--limit-groups") + 1]) if "--limit-groups" in args else None
    only = set(args[args.index("--only") + 1].split(",")) if "--only" in args else None
    main(args[0], lim, only)
