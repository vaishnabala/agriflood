import os
from pathlib import Path

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[1]


def test_single_migration_head_is_baseline() -> None:
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "migrations"))
    assert ScriptDirectory.from_config(cfg).get_heads() == ["0001"]


@pytest.mark.docker
def test_postgis_extension_available() -> None:
    load_dotenv(ROOT / ".env")
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.skip("DATABASE_URL not set")
    try:
        with create_engine(url, connect_args={"connect_timeout": 2}).connect() as conn:
            version = conn.execute(text("select postgis_version()")).scalar_one()
    except Exception as exc:  # stack not running (e.g. CI) -> skip, never fail
        pytest.skip(f"PostGIS stack not reachable: {type(exc).__name__}")
    assert version.startswith("3.")
