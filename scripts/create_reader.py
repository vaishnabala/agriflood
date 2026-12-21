"""Create the agent's read-only database login and write AGENT_DATABASE_URL into .env.

Usage: uv run python scripts/create_reader.py   (run after `alembic upgrade head`; idempotent)
"""

import os
import secrets
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, make_url, text

ROOT = Path(__file__).resolve().parents[1]
USER = "agriflood_agent"


def main() -> None:
    load_dotenv(ROOT / ".env")
    admin = os.environ["DATABASE_URL"]
    password = secrets.token_hex(16)  # hex only: safe to inline (DDL cannot take parameters)
    with create_engine(admin).begin() as conn:
        exists = conn.execute(
            text("SELECT 1 FROM pg_roles WHERE rolname = :u"), {"u": USER}
        ).first()
        verb = "ALTER" if exists else "CREATE"
        conn.execute(text(f"{verb} ROLE {USER} LOGIN PASSWORD '{password}'"))
        conn.execute(text(f"GRANT agriflood_reader TO {USER}"))
        conn.execute(text(f"ALTER ROLE {USER} SET default_transaction_read_only = on"))
    url = make_url(admin).set(username=USER, password=password)
    env = ROOT / ".env"
    lines = [
        ln for ln in env.read_text("utf-8").splitlines()
        if not ln.startswith("AGENT_DATABASE_URL=")
    ]  # fmt: skip
    lines.append(f"AGENT_DATABASE_URL={url.render_as_string(hide_password=False)}")
    env.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"role {USER} ready; AGENT_DATABASE_URL written to .env")


if __name__ == "__main__":
    main()
