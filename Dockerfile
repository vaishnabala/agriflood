# Targets:  api    (FastAPI + dashboard, no ML stack)
#           worker (batch jobs: preprocessing, inference, training on CPU)
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS base
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock README.md ./

FROM base AS api-deps
RUN uv sync --frozen --no-group ml --no-group dev --no-install-project

FROM base AS worker-deps
RUN uv sync --frozen --no-group dev --no-install-project

FROM python:3.12-slim-bookworm AS runtime
WORKDIR /app
# libexpat1: needed by the bundled GDAL in rasterio/pyogrio wheels
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/* && useradd --create-home app
ENV PYTHONPATH=/app/src PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1
COPY src ./src
COPY config ./config
COPY dashboard ./dashboard
COPY migrations ./migrations
COPY alembic.ini ./
COPY data/catalog ./data/catalog

FROM runtime AS worker
COPY --from=worker-deps /app/.venv ./.venv
COPY scripts ./scripts
USER app
CMD ["python", "scripts/map_flood.py", "--help"]

FROM runtime AS api
COPY --from=api-deps /app/.venv ./.venv
USER app
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=5s --retries=5 \
    CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8080/health')"
CMD ["uvicorn", "agriflood.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
