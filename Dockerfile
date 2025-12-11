# Stage 1 — build (só exporta requirements)
FROM ghcr.io/astral-sh/uv:python3.12-bookworm AS builder

WORKDIR /app
COPY pyproject.toml uv.lock ./

# Exporta para requirements.txt
RUN uv export --frozen --no-dev --no-hashes > requirements.txt

# Stage 2 — runtime
FROM anyscale/ray:2.52.0-slim-py312 AS runtime

WORKDIR /app

# Instala dependências no Python do sistema
COPY --from=builder /app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia código
COPY src ./src

ENV PYTHONPATH="/app/src:$PYTHONPATH"

EXPOSE 8000 8265

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/-/healthz || exit 1
