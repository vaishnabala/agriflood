"""flood results, analysis jobs and a read-only role for the agent

Revision ID: 0003
Revises: 0002
"""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE region_impact (
            event text NOT NULL,
            method text NOT NULL,
            shape_id text NOT NULL REFERENCES admin_boundaries (shape_id),
            region_ha double precision NOT NULL,
            observed_ha double precision NOT NULL,
            flooded_ha double precision NOT NULL,
            cropland_observed_ha double precision NOT NULL,
            flooded_cropland_ha double precision NOT NULL,
            pct_cropland_flooded double precision,
            observed_frac double precision NOT NULL,
            PRIMARY KEY (event, method, shape_id)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE flood_polygons (
            id bigserial PRIMARY KEY,
            event text NOT NULL,
            method text NOT NULL,
            area_ha double precision NOT NULL,
            geom geometry(Geometry, 4326) NOT NULL
        )
        """
    )
    op.execute("CREATE INDEX flood_polygons_geom_gist ON flood_polygons USING GIST (geom)")
    op.execute("CREATE INDEX flood_polygons_event ON flood_polygons (event, method)")
    op.execute(
        """
        CREATE TABLE analyses (
            id uuid PRIMARY KEY,
            status text NOT NULL CHECK (status IN ('queued', 'running', 'done', 'failed')),
            request jsonb NOT NULL,
            result jsonb,
            error text,
            created_at timestamptz NOT NULL DEFAULT now(),
            finished_at timestamptz
        )
        """
    )
    # The agent connects as a member of this role: it can read, never write.
    op.execute(
        """
        DO $$ BEGIN
            IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'agriflood_reader') THEN
                CREATE ROLE agriflood_reader NOLOGIN;
            END IF;
        END $$
        """
    )
    op.execute("GRANT USAGE ON SCHEMA public TO agriflood_reader")
    op.execute(
        "GRANT SELECT ON admin_boundaries, region_impact, flood_polygons TO agriflood_reader"
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS analyses, flood_polygons, region_impact")
    op.execute("REVOKE ALL ON admin_boundaries FROM agriflood_reader")
    op.execute("REVOKE ALL ON SCHEMA public FROM agriflood_reader")
    op.execute("DROP ROLE IF EXISTS agriflood_reader")
