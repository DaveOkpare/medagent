# The sandbox in one image: dependencies, the EMR database and the API an assistant's tools call --
# the read-only patient record, the clinic diary a conversation books through, and the emergency
# control room it dispatches through. medagent.db is generated during the build from the records in
# src/data (the labs stored apart from emr.json are joined back by data.corpus_files), so a container
# needs no volumes, no setup and no network.
#
#   docker build -t medagent .
#   docker run -d --name medagent -p 8000:8000 medagent
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim
ENV UV_PYTHON_DOWNLOADS=0
WORKDIR /app

# Dependencies first, so editing the code below does not reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-install-project
ENV PATH="/app/.venv/bin:$PATH"

# Only what building the database and serving it needs. data.calendar_snapshot reads
# jobs.common.date_offsets, so that one module travels with it.
COPY src/schema/ src/schema/
COPY src/data/ src/data/
COPY src/medagent/ src/medagent/
COPY src/sandbox/ src/sandbox/
COPY src/jobs/__init__.py src/jobs/__init__.py
COPY src/jobs/common/__init__.py src/jobs/common/date_offsets.py src/jobs/common/

# /app/src is the import root: sandbox/db.py imports `data` and `schema` from it.
WORKDIR /app/src
RUN python -m sandbox.db

EXPOSE 8000
CMD ["uvicorn", "sandbox.api:app", "--host", "0.0.0.0", "--port", "8000"]
