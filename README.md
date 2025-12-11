# Ray Serve Anomaly Detection API

![CI](https://github.com/maikereis/anomaly-detection-system/actions/workflows/ray-serve-build.yaml/badge.svg)
![Coverage](https://raw.githubusercontent.com/maikereis/anomaly-detection-system/gh-pages/coverage.svg)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
![Issues](https://img.shields.io/github/issues/maikereis/anomaly-detection-system)

Production-ready anomaly detection service for industrial sensor time-series data, built with Ray Serve and MLflow integration.

---

## Overview

This package replaces embedded Python code previously stored directly in Kubernetes ConfigMaps:

```yaml
# Before: Code embedded in ConfigMap (anti-pattern)
apiVersion: v1
kind: ConfigMap
metadata:
  name: ray-serve-app
data:
  serve_app.py: |
    import mlflow
    from ray import serve
    # ... 100+ lines of untestable, unversioned code
```

```yaml
# After: ConfigMap contains only configuration
apiVersion: v1
kind: ConfigMap
metadata:
  name: ray-serve-config
data:
  MLFLOW_TRACKING_URI: "http://mlflow:5000"
  RAY_LOGGING_LEVEL: "INFO"
```

### Problems Solved

| Embedded Code | Packaged Code |
|---------------|---------------|
| No unit testing | Full pytest coverage |
| No version control for logic | Git-tracked changes |
| No IDE support or linting | Ruff, mypy, pre-commit |
| Configuration mixed with code | 12-factor app configuration |
| Difficult to debug | Structured logging, testable modules |

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        Ray Serve Cluster                         │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │                   AnomalyDetector                          │  │
│  │  ┌─────────────┐  ┌─────────────┐   ┌───────────────────┐  │  │
│  │  │   /health   │  │  /predict   │   │ /predict/.../batch│  │  │
│  │  └─────────────┘  └──────┬──────┘   └────────┬──────────┘  │  │
│  │                          │                   │             │  │
│  │                    ┌─────▼─────┐       ┌─────▼─────┐       │  │
│  │                    │load_model │       │load_model │       │  │
│  │                    └─────┬─────┘       └─────┬─────┘       │  │
│  └──────────────────────────┼───────────────────┼─────────────┘  │
│                             │                   │                │
└─────────────────────────────┼───────────────────┼────────────────┘
                              │                   │
              ┌───────────────▼───────────────────▼───────────────┐
              │                  MLflow Registry                  │
              │     models:/model_od_{series_id}/Production       │
              └───────────────────────┬───────────────────────────┘
                                      │
                              (if model not found)
                                      │
                              ┌───────▼────────┐
                              │ ZScoreFallback │
                              │  (threshold=3) │
                              └────────────────┘
```

### Fallback Strategy

When a model isn't found in MLflow Registry, the service falls back to a Z-score detector:

1. **MLflow model found**: Use trained model for prediction
2. **MLflow model not found**: Log warning, use Z-score fallback
3. **MLflow connection error**: Log error, use Z-score fallback

This ensures availability during model registry outages, trading accuracy for resilience.

## Project Structure

```
ray-serve-app/
├── src/
│   ├── __init__.py
│   ├── config.py          # Pydantic settings with env validation
│   ├── fallback.py        # Z-score fallback detector
│   └── production.py      # Ray Serve deployment
├── tests/
│   ├── conftest.py        # Pytest fixtures, MLflow mocks
│   ├── test_batch.py      # Batch endpoint tests
│   ├── test_detector.py   # Core detector tests
│   └── test_performance.py
├── pyproject.toml
└── Dockerfile
```

## Requirements

- Python 3.12+
- Ray 2.52.0+
- MLflow 3.6.0+

---

## Getting Started

### Installation

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh

cd ray-serve-app
uv sync --all-extras
uv run pre-commit install
```

### Running Locally

```bash
serve run src.production:app
```

### Running Tests

```bash
uv run pytest tests/ -v
uv run pytest tests/ -v --cov=src --cov-report=html
```

### Linting and Type Checking

```bash
uv run ruff check src/ tests/
uv run ruff format src/ tests/
uv run mypy src/
```

---

## Configuration

All configuration is managed via environment variables or `.env` file:

| Variable | Default | Description |
|----------|---------|-------------|
| `MLFLOW_TRACKING_URI` | `http://mlflow:5000` | MLflow server URL |
| `RAY_LOGGING_LEVEL` | `INFO` | Log level |
| `MODEL_PREFIX` | `model_od_` | Prefix for model names in MLflow |
| `MODEL_DEFAULT_VERSION` | `Production` | Default model stage |
| `ZSCORE_THRESHOLD` | `3.0` | Z-score threshold for fallback |
| `MIN_REPLICAS` | `1` | Minimum autoscaling replicas |
| `MAX_REPLICAS` | `10` | Maximum autoscaling replicas |
| `TARGET_ONGOING_REQUESTS` | `5` | Target concurrent requests per replica |

---

## API Reference

### Health Check

```
GET /health
GET /-/healthz
GET /healthz
```

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2024-01-15T10:30:00Z"
}
```

### Single Prediction

```
POST /predict/{series_id}?version=Production
Content-Type: application/json
```

**Request:**
```json
{
  "timestamp": "2024-01-15T10:30:00Z",
  "value": 42.5
}
```

**Response:**
```json
{
  "anomaly": false,
  "series_id": "sensor_001",
  "model_version": "Production",
  "model_source": "mlflow",
  "timestamp": "2024-01-15T10:30:00Z",
  "value": 42.5,
  "processed_at": "2024-01-15T10:30:01Z"
}
```

### Batch Prediction

```
POST /predict/{series_id}/batch?version=Production
Content-Type: application/json
```

**Request:**
```json
{
  "data": [
    {"timestamp": "2024-01-15T10:30:00Z", "value": 42.5},
    {"timestamp": "2024-01-15T10:31:00Z", "value": 43.1},
    {"timestamp": "2024-01-15T10:32:00Z", "value": 150.0}
  ]
}
```

**Response:**
```json
{
  "series_id": "sensor_001",
  "model_version": "Production",
  "model_source": "mlflow",
  "total_points": 3,
  "results": [
    {"timestamp": "2024-01-15T10:30:00Z", "value": 42.5, "anomaly": false},
    {"timestamp": "2024-01-15T10:31:00Z", "value": 43.1, "anomaly": false},
    {"timestamp": "2024-01-15T10:32:00Z", "value": 150.0, "anomaly": true}
  ],
  "processed_at": "2024-01-15T10:30:01Z"
}
```

---

## Deployment

### Docker

```bash
docker build -t ray-serve-anomaly-detector:latest .
docker run -p 8000:8000 \
  -e MLFLOW_TRACKING_URI=http://mlflow:5000 \
  ray-serve-anomaly-detector:latest
```

### Kubernetes

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ray-serve-anomaly-detector
spec:
  template:
    spec:
      containers:
        - name: ray-serve
          image: anomaly-detector:latest
          envFrom:
            - configMapRef:
                name: ray-serve-config
            - secretRef:
                name: mlflow-credentials
          command: ["serve", "run", "src.production:app"]
          ports:
            - containerPort: 8000
          livenessProbe:
            httpGet:
              path: /health
              port: 8000
            initialDelaySeconds: 10
            periodSeconds: 5
          readinessProbe:
            httpGet:
              path: /health
              port: 8000
            initialDelaySeconds: 5
            periodSeconds: 3
```

---

## Development Workflow

```bash
# 1. Make changes
vim src/production.py

# 2. Format and lint
uv run ruff format .
uv run ruff check .

# 3. Run tests
uv run pytest tests/ -v

# 4. Commit (pre-commit hooks run automatically)
git add .
git commit -m "feat: add new feature"

# 5. Build and test Docker image
docker build -t ray-serve-anomaly-detector:dev .
docker run -p 8000:8000 ray-serve-anomaly-detector:dev
```

---

## License

MIT
