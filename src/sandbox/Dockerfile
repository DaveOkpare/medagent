# The sandbox EMR environment in one image: dependencies, the database, and the
# API. medagent.db is generated during the build from the JSON records in
# src/data, so a container needs no volumes, no setup, and no network.
#
# Build from the repository root -- the context is the repo, not this directory:
#   docker build -f src/sandbox/Dockerfile -t medagent-sandbox .
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim
ENV UV_PYTHON_DOWNLOADS=0
WORKDIR /app

# Dependencies first, so editing the code below does not reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-install-project
ENV PATH="/app/.venv/bin:$PATH"

# Only what building the database and serving it needs.
COPY src/schema/ src/schema/
COPY src/data/ src/data/
COPY src/sandbox/ src/sandbox/

# /app/src is the import root: sandbox/db.py imports `data` and `schema` from it.
WORKDIR /app/src
RUN python -m sandbox.db

EXPOSE 8000
CMD ["uvicorn", "sandbox.api:app", "--host", "0.0.0.0", "--port", "8000"]
