.PHONY: help install install-dev test test-cov lint format type-check \
        pre-commit-install pre-commit-run build build-multiplatform \
        run-local run-docker test-health test-predict clean

# Variáveis
IMAGE_NAME := ray-serve-anomaly-detector
IMAGE_TAG := $(shell git rev-parse --short HEAD 2>/dev/null || echo "dev")
REGISTRY := ghcr.io/maikereis/your-repo

# Host e porta do Ray Serve (opcional)
RAY_HOST ?= localhost
RAY_PORT ?= 8000

help: ## Mostra esta mensagem de ajuda
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-22s\033[0m %s\n", $$1, $$2}'

install: ## Instala dependências com uv
	uv sync

install-dev: ## Instala dependências de desenvolvimento
	uv sync --all-extras

test: ## Roda testes
	uv run pytest tests/ -v

test-cov: ## Roda testes com coverage
	uv run pytest tests/ -v --cov=src --cov-report=term-missing --cov-report=html

lint: ## Roda linter (ruff)
	uv run ruff check src/ tests/

format: ## Formata código com ruff
	uv run ruff format src/ tests/
	uv run ruff check --fix src/ tests/

type-check: ## Type checking com mypy
	uv run mypy src/

pre-commit-install: ## Instala pre-commit hooks
	uv run pre-commit install

pre-commit-run: ## Roda pre-commit em todos arquivos
	uv run pre-commit run --all-files

build: ## Build Docker image localmente
	docker build -t $(IMAGE_NAME):$(IMAGE_TAG) .
	docker tag $(IMAGE_NAME):$(IMAGE_TAG) $(IMAGE_NAME):latest

build-multiplatform: ## Build multi-platform image
	docker buildx build \
		--platform linux/amd64,linux/arm64 \
		-t $(REGISTRY)/$(IMAGE_NAME):$(IMAGE_TAG) \
		-t $(REGISTRY)/$(IMAGE_NAME):latest \
		--push .

run-local: ## Roda aplicação localmente via Ray Serve
	@echo "➡️ Rodando Ray Serve em http://0.0.0.0:8000"
	serve run serve.yaml

run-docker: build ## Roda aplicação no Docker
	docker run -p 8000:8000 \
		-e MLFLOW_TRACKING_URI=http://host.docker.internal:5000 \
		$(IMAGE_NAME):latest

# Testing endpoints
test-health: ## Testa endpoint de health
	curl -f http://localhost:8000/-/healthz

test-predict: ## Testa endpoint de predição
	curl -X POST http://localhost:8000/predict/series_test \
		-H "Content-Type: application/json" \
		-d '{"timestamp": "2024-01-01T00:00:00Z", "value": 123.45}'

# Cleanup
clean: ## Remove arquivos temporários
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	rm -rf htmlcov/
	rm -f .coverage
	rm -f coverage.xml
