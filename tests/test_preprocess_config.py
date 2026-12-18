import tempfile
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from agriflood.core.config import load_events
from agriflood.core.preprocess_config import DEFAULT_PREPROCESS_PATH, load_preprocess
from agriflood.core.scratch import configure_scratch, scratch_dir


def test_default_config_loads_and_covers_every_event() -> None:
    cfg = load_preprocess()
    assert cfg.grid.resolution_m == 10
    assert set(cfg.grid.crs) == set(load_events().events)
    assert 6 not in cfg.s2.scl_mask_classes  # water must never be masked as cloud
    assert cfg.s1.speckle.size % 2 == 1


def test_even_speckle_window_rejected(tmp_path: Path) -> None:
    raw = yaml.safe_load(DEFAULT_PREPROCESS_PATH.read_text(encoding="utf-8"))
    raw["s1"]["speckle"]["size"] = 4
    p = tmp_path / "p.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError, match="odd"):
        load_preprocess(p)


def test_scratch_dir_follows_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGRIFLOOD_TMP", str(tmp_path / "scratch"))
    assert scratch_dir() == tmp_path / "scratch"
    old = tempfile.tempdir
    try:
        assert configure_scratch() == tmp_path / "scratch"
        assert Path(tempfile.gettempdir()) == tmp_path / "scratch"
    finally:
        tempfile.tempdir = old
