FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS builder
ENV UV_PYTHON_DOWNLOADS=0
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-install-project
COPY src/ src/
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-editable
COPY seed/ seed/
RUN uv run --no-sync python seed/build_db.py

FROM python:3.13-slim
WORKDIR /app
COPY --from=builder /app/.venv .venv
COPY --from=builder /app/medagent.db .
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
CMD ["uvicorn", "medagent.main:app", "--host", "0.0.0.0", "--port", "8000"]
