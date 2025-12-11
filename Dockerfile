# Stage 1 — build environment
FROM ghcr.io/astral-sh/uv:python3.12-bookworm AS builder

WORKDIR /app

# Copiar somente o necessário antes do código
COPY pyproject.toml uv.lock ./

# Instalar dependências com cache
RUN uv sync --frozen --no-dev

# Copiar código de app
COPY src ./src

# Stage 2 — runtime
FROM anyscale/ray:2.52.0-slim-py312 AS runtime

WORKDIR /app

# Copiar ambiente virtual pronto
COPY --from=builder /app/.venv /app/.venv

# Copiar código
COPY --from=builder /app/src /app/src

# Certificar venv no PATH
ENV PATH="/app/.venv/bin:$PATH"

# Expõe portas
EXPOSE 8000 8265

# Healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/-/healthz || exit 1

# Entrypoint padrão para uvicorn
ENTRYPOINT ["uv", "run", "serve"]
CMD ["run", "src.production:app", "--host", "0.0.0.0", "--port", "8000"]
