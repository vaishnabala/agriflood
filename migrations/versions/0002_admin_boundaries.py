"""admin boundaries table with GIST index

Revision ID: 0002
Revises: 0001
"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS admin_boundaries (
            shape_id     text PRIMARY KEY,
            level        text NOT NULL CHECK (level IN ('ADM2', 'ADM3')),
            name         text NOT NULL,
            iso          text NOT NULL,
            snapshot_url text,
            geom         geometry(MultiPolygon, 4326) NOT NULL
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS admin_boundaries_geom_gist "
        "ON admin_boundaries USING GIST (geom)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS admin_boundaries_level_name ON admin_boundaries (level, name)"
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS admin_boundaries")
