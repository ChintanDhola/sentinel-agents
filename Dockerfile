# ---------------------------------------------------------------------------
# Multi-stage production image for sentinel-agents (API, Celery worker, UI)
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --upgrade pip setuptools wheel && \
    pip install .

# ---------------------------------------------------------------------------
# Runtime stage
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PATH="/opt/venv/bin:$PATH" \
    CHROMA_PERSIST_DIR=/app/data/chroma

RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid 1000 sentinel && \
    useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash sentinel

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=sentinel:sentinel pyproject.toml README.md ./
COPY --chown=sentinel:sentinel src ./src

RUN mkdir -p /app/data/chroma && chown -R sentinel:sentinel /app/data

USER sentinel

EXPOSE 8080 8501

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8080"]
