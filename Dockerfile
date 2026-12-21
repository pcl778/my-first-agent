# Stage 1: Build virtual environment with uv (no dev dependencies, non-editable install)
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

WORKDIR /app

ARG UV_DEFAULT_INDEX=https://pypi.org/simple
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    UV_DEFAULT_INDEX=${UV_DEFAULT_INDEX}

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

# Stage 2: Minimal non-root runtime image
FROM python:3.12-slim-bookworm AS runtime

WORKDIR /app

RUN groupadd --system app \
    && useradd --system --gid app --home /app app \
    && mkdir -p /app/chroma_db /app/data/runtime \
    && chown -R app:app /app

COPY --from=builder --chown=app:app /app/.venv /app/.venv
COPY --chown=app:app data/corpus /app/data/corpus

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    SERVICE__DATA_DIR=/app/data/runtime

USER app
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["cxsim", "serve", "--host", "0.0.0.0", "--port", "8000"]
