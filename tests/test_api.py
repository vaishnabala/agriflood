"""API contract tests on a seeded PostGIS (skipped when the stack is down)."""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from agriflood.analytics.store import replace_results
from agriflood.api.app import create_app

ROOT = Path(__file__).resolve().parents[1]
EVENT, METHOD, SID = "godavari_2022", "test-fixture", "TEST-REGION-1"
SQUARE = "MULTIPOLYGON(((80 17,80.1 17,80.1 17.1,80 17.1,80 17)))"
FLOOD = "POLYGON((80.01 17.01,80.02 17.01,80.02 17.02,80.01 17.02,80.01 17.01))"


def _polygon(w: float, s: float, e: float, n: float) -> dict[str, object]:
    return {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}


AOI = _polygon(80, 17, 80.05, 17.05)
BOWTIE = {"type": "Polygon", "coordinates": [[[0, 0], [1, 1], [1, 0], [0, 1], [0, 0]]]}


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    load_dotenv(ROOT / ".env")
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.skip("DATABASE_URL not set")
    engine = create_engine(url, connect_args={"connect_timeout": 2})
    try:
        with engine.begin() as c:
            c.execute(
                text(
                    "INSERT INTO admin_boundaries (shape_id, level, name, iso, geom) VALUES "
                    "(:i, 'ADM2', 'Fixtureland', 'IND', ST_GeomFromText(:g, 4326)) "
                    "ON CONFLICT (shape_id) DO NOTHING"
                ),
                {"i": SID, "g": SQUARE},
            )
    except Exception as exc:
        pytest.skip(f"PostGIS stack not reachable: {type(exc).__name__}")
    row = {
        "shape_id": SID, "region_ha": 100.0, "observed_ha": 90.0, "flooded_ha": 10.0,
        "cropland_observed_ha": 50.0, "flooded_cropland_ha": 5.0, "pct_cropland_flooded": 10.0,
        "observed_frac": 0.9,
    }  # fmt: skip
    replace_results(engine, EVENT, METHOD, [row], [(FLOOD, 1.2)])
    try:
        with TestClient(create_app(url)) as c:
            yield c
    finally:
        replace_results(engine, EVENT, METHOD, [])
        with engine.begin() as c:
            c.execute(text("DELETE FROM admin_boundaries WHERE shape_id = :i"), {"i": SID})
            c.execute(text("DELETE FROM analyses WHERE request->>'method' = :m"), {"m": METHOD})


pytestmark = pytest.mark.docker


def test_impact_and_region(client: TestClient) -> None:
    body = client.get(f"/events/{EVENT}/impact", params={"method": METHOD}).json()
    assert body["items"][0]["flooded_cropland_ha"] == 5.0
    assert client.get(f"/regions/{SID}/impact").json()[0]["name"] == "Fixtureland"


def test_errors_share_one_shape(client: TestClient) -> None:
    missing = client.get("/regions/nope/impact")
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "not_found"
    bad = client.get(f"/events/{EVENT}/impact", params={"order": "1;drop table x"})
    assert bad.status_code == 422 and bad.json()["error"]["code"] == "invalid_request"


def test_geojson(client: TestClient) -> None:
    fc = client.get(f"/events/{EVENT}/flood.geojson", params={"method": METHOD}).json()
    assert len(fc["features"]) == 1
    empty = client.get(
        f"/events/{EVENT}/flood.geojson", params={"method": METHOD, "bbox": "0,0,1,1"}
    ).json()
    assert empty["features"] == []
    d = client.get(f"/events/{EVENT}/districts.geojson", params={"method": METHOD}).json()
    assert d["features"][0]["properties"]["name"] == "Fixtureland"


def _request(**over: object) -> dict[str, object]:
    return {"event": EVENT, "method": METHOD, "start_date": "2022-07-12",
            "end_date": "2022-07-20", "aoi": AOI, **over}  # fmt: skip


def test_analysis_job_runs(client: TestClient) -> None:
    created = client.post("/analyses", json=_request())
    assert created.status_code == 202
    job = client.get(f"/analyses/{created.json()['id']}").json()
    assert job["status"] == "done", job
    assert job["result"]["polygons"] == 1 and 100 < job["result"]["flooded_ha"] < 130


@pytest.mark.parametrize(
    "over",
    [
        {"aoi": BOWTIE},
        {"aoi": _polygon(70, 10, 90, 30)},
        {"start_date": "2021-01-01", "end_date": "2021-01-02"},
        {"event": "nope"},
    ],
    ids=["self-intersecting", "too-large", "outside-window", "unknown-event"],
)  # fmt: skip
def test_analysis_rejects_bad_input(client: TestClient, over: dict[str, object]) -> None:
    r = client.post("/analyses", json=_request(**over))
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request"
