FROM ghcr.io/astral-sh/uv:0.11.19 AS uv
FROM python:3.12-slim AS dependencies
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-install-project

FROM dependencies AS semantic-dependencies
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-install-project --extra semantic

FROM dependencies AS base
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-editable
COPY data ./data
ENV PATH="/app/.venv/bin:$PATH"

FROM base AS test
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-editable
COPY . .
CMD ["pytest", "-q"]

FROM base AS runtime
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=3 CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]
CMD ["uvicorn", "rag_reliability_lab.api:app", "--host", "0.0.0.0", "--port", "8000"]

FROM runtime AS semantic
USER root
COPY --from=semantic-dependencies /app/.venv /app/.venv
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-editable --extra semantic && \
    mkdir -p /models /cache && chown 10001:10001 /models /cache
ENV HOME=/tmp HF_HOME=/tmp/huggingface HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
USER 10001:10001

# Plain `docker build .` keeps the lightweight default too.
FROM runtime AS default
