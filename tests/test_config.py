import datetime as dt
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from agriflood.core.config import load_events


def test_default_events_load() -> None:
    cfg = load_events()
    assert set(cfg.events) == {"godavari_2022", "assam_2022"}
    assert cfg.events["godavari_2022"].role == "primary"
    assert cfg.events["godavari_2022"].flood[0] == dt.date(2022, 7, 12)
    assert "Mulugu" in cfg.events["godavari_2022"].districts
    assert cfg.events["assam_2022"].bbox is None  # derived from districts at run time
    assert cfg.seed == 42


def _write(tmp_path: Path, **overrides: object) -> Path:
    ev = {
        "name": "t",
        "role": "primary",
        "bbox": [80, 16, 81, 17],
        "pre_flood": ["2022-07-01", "2022-07-05"],
        "flood": ["2022-07-10", "2022-07-12"],
        "kharif": ["2022-06-01", "2022-10-31"],
    }
    ev.update(overrides)
    p = tmp_path / "e.yaml"
    p.write_text(yaml.safe_dump({"seed": 1, "events": {"t": ev}}))
    return p


def test_valid_custom_file(tmp_path: Path) -> None:
    assert "t" in load_events(_write(tmp_path)).events


@pytest.mark.parametrize(
    "bad",
    [
        {"bbox": [82, 16, 81, 17]},
        {"bbox": [80, 16, 181, 17]},
        {"flood": ["2022-07-12", "2022-07-10"]},
        {"flood": ["2022-07-03", "2022-07-12"]},
        {"role": "other"},
        {"bbox": None, "districts": []},
        {"aoi_buffer_deg": -1},
    ],
)
def test_invalid_rejected(tmp_path: Path, bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        load_events(_write(tmp_path, **bad))


def test_districts_without_bbox_ok(tmp_path: Path) -> None:
    ev = _write(tmp_path, bbox=None, districts=["A", "B"])
    assert load_events(ev).events["t"].districts == ("A", "B")
