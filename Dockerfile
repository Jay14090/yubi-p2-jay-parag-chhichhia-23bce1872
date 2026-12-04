# syntax=docker/dockerfile:1.7
FROM python:3.12.8-slim-bookworm AS builder
COPY --from=ghcr.io/astral-sh/uv:0.11.27 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY README.md ./
RUN uv sync --frozen --no-dev --no-editable

FROM python:3.12.8-slim-bookworm AS runtime
RUN useradd --create-home --uid 10001 lantern
WORKDIR /app
COPY --from=builder --chown=lantern:lantern /app/.venv /app/.venv
COPY --chown=lantern:lantern config ./config
COPY --chown=lantern:lantern data/sample ./data/sample
COPY --chown=lantern:lantern data/calendars ./data/calendars
# Hidden truth of the synthetic sample: read only by the evaluation code (INV-13).
COPY --chown=lantern:lantern data/truth/sample ./data/truth/sample
ENV PATH="/app/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER lantern
ENTRYPOINT ["lantern"]
CMD ["run", "--out", "/app/out"]
