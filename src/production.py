"""
Ray Serve - Anomaly Detection API
Production-ready deployment com MLflow integration e circuit breaker
"""

import asyncio
import logging
import os
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Protocol

import mlflow
from ray import serve
from starlette.requests import Request
from starlette.responses import JSONResponse

from .circuit_breaker import CircuitBreaker
from .config import config
from .fallback import ZScoreFallback

# Configurar logging
logging.basicConfig(
    level=config.ray_logging_level,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class MLflowModel(Protocol):
    def predict(self, data: Sequence[Sequence[float]]) -> Sequence[Any]: ...


class AnomalyDetectorLogic:
    """
    Lógica de detecção de anomalias (testável sem Ray Serve).
    Implementa circuit breaker com recovery para MLflow.
    """

    def __init__(self) -> None:
        """Inicializa detector e cliente MLflow com circuit breaker"""
        # Desabilitar retries do MLflow ANTES de qualquer operação
        os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] = "0"
        os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] = "2"

        mlflow.set_tracking_uri(config.mlflow_tracking_uri)
        self.client = mlflow.MlflowClient()
        self.fallback = ZScoreFallback(threshold=config.zscore_threshold)

        # Circuit breaker com recovery
        cb_config = config.get_circuit_breaker_config()
        self.circuit_breaker = CircuitBreaker(
            name="mlflow",
            retry_interval=cb_config["retry_interval"],
            startup_retries=cb_config["startup_retries"],
            startup_delay=cb_config["startup_delay"],
            failure_threshold=cb_config["failure_threshold"],
        )

        # Tenta conectar ao MLflow com retry
        mlflow_available = self.circuit_breaker.startup_with_retry(
            self._check_mlflow_health
        )

        if mlflow_available:
            logger.info(
                f"✅ MLflow available at {config.mlflow_tracking_uri} - "
                f"Models will be loaded from registry"
            )
        else:
            logger.warning(
                f"⚠️ MLflow unavailable at {config.mlflow_tracking_uri} - "
                f"Circuit breaker OPEN, will retry every {cb_config['retry_interval']}s"
            )

        logger.info(
            f"AnomalyDetector initialized - "
            f"MLflow: {config.mlflow_tracking_uri}, "
            f"Autoscaling: {config.min_replicas}-{config.max_replicas} replicas"
        )

    def _check_mlflow_health(self) -> bool:
        """
        Verifica se o MLflow está disponível.

        Returns:
            True se MLflow está respondendo, False caso contrário
        """
        try:
            self.client.search_registered_models(max_results=1)
            return True
        except Exception as e:
            logger.debug(f"MLflow health check failed: {e}")
            return False

    @property
    def mlflow_available(self) -> bool:
        """Compatibilidade: retorna se MLflow está disponível"""
        return self.circuit_breaker.is_available

    async def start_background_tasks(self) -> None:
        """Inicia tasks de background (recovery do circuit breaker)"""
        await self.circuit_breaker.start_background_recovery()

    async def stop_background_tasks(self) -> None:
        """Para tasks de background"""
        await self.circuit_breaker.stop_background_recovery()

    def load_model(
        self, series_id: str, version: str | None = None
    ) -> tuple[MLflowModel | ZScoreFallback, str]:
        """
        Carrega modelo do MLflow Registry ou usa fallback.
        Circuit breaker gerencia disponibilidade e recovery.
        """
        version = version or config.model_default_version

        # Circuit breaker verifica se deve tentar
        if not self.circuit_breaker.should_attempt():
            logger.debug(
                f"Circuit breaker {self.circuit_breaker.state.value}: "
                f"routing {series_id} to fallback"
            )
            return self.fallback, "fallback"

        try:
            model_name = f"{config.model_prefix}{series_id}"
            model_uri = f"models:/{model_name}/{version}"

            model = mlflow.pyfunc.load_model(model_uri)

            # Sucesso - registra no circuit breaker
            self.circuit_breaker.record_success()
            logger.info(f"✓ Loaded model {model_name}:{version} from MLflow")
            return model, "mlflow"

        except mlflow.exceptions.MlflowException as e:
            # Modelo não encontrado - NÃO é falha do MLflow
            if "RESOURCE_DOES_NOT_EXIST" in str(e) or "not found" in str(e).lower():
                logger.warning(f"⚠ Model {series_id} not found, using fallback")
                # Registra sucesso porque MLflow respondeu corretamente
                self.circuit_breaker.record_success()
                return self.fallback, "fallback"

            # Outra falha do MLflow - registra no circuit breaker
            logger.warning(f"⚠ MLflow error for {series_id}: {e}")
            self.circuit_breaker.record_failure()
            return self.fallback, "fallback"

        except Exception as e:
            # Falha de conexão ou erro inesperado
            logger.error(f"✗ Error loading model {series_id}: {e}")
            self.circuit_breaker.record_failure()
            return self.fallback, "fallback"

    async def __call__(self, request: Request) -> JSONResponse:
        """Endpoint principal para detecção de anomalias."""
        path = request.url.path
        method = request.method

        # Health check endpoint (GET only)
        if path in ["/-/healthz", "/health", "/healthz"]:
            if method != "GET":
                return JSONResponse(
                    status_code=405, content={"error": "Method not allowed, use GET"}
                )

            # Incluir status detalhado do circuit breaker
            cb_status = self.circuit_breaker.get_status()
            health_status = {
                "status": "healthy",
                "mlflow_available": self.circuit_breaker.is_available,
                "circuit_breaker": {
                    "state": cb_status["state"],
                    "failure_count": cb_status["failure_count"],
                },
                "timestamp": datetime.now(UTC).isoformat(),
            }
            return JSONResponse(health_status)

        # Root endpoint - API documentation (GET only)
        if path == "/":
            if method == "GET":
                return JSONResponse(
                    {
                        "service": "Ray Serve Anomaly Detector",
                        "version": "1.0.0",
                        "mlflow_available": self.circuit_breaker.is_available,
                        "circuit_breaker_state": self.circuit_breaker.state.value,
                        "endpoints": {
                            "health": "GET /-/healthz",
                            "predict_single": "POST /predict/{series_id}",
                            "predict_batch": "POST /predict/{series_id}/batch",
                        },
                        "status": "ready",
                    }
                )
            return JSONResponse(
                status_code=405,
                content={
                    "error": "Method not allowed. See GET / for API documentation"
                },
            )

        # All prediction endpoints require POST
        if method != "POST":
            return JSONResponse(
                status_code=405,
                content={
                    "error": "Method not allowed",
                    "hint": "Use POST with JSON body for predictions",
                },
            )

        # Batch prediction endpoint
        if "/batch" in path:
            return await self._predict_batch(request)

        # Single prediction endpoint
        return await self._predict_single(request)

    async def _predict_single(self, request: Request) -> JSONResponse:
        """Predição individual."""
        path = request.url.path
        series_id = path.split("/")[-1]

        # Parse JSON with error handling
        try:
            body = await request.json()
        except Exception as e:
            logger.error(f"JSON parsing error: {e}", exc_info=True)
            return JSONResponse(
                status_code=400,
                content={
                    "error": "Invalid JSON in request body",
                    "detail": str(e),
                    "hint": "Ensure Content-Type: application/json and valid JSON body",
                },
            )

        try:
            timestamp = body.get("timestamp")
            value = body.get("value")

            if not all([series_id, timestamp is not None, value is not None]):
                return JSONResponse(
                    status_code=400,
                    content={
                        "error": "Missing required fields",
                        "required": ["series_id (in path)", "timestamp", "value"],
                        "received": {
                            "series_id": series_id,
                            "timestamp": timestamp,
                            "value": value,
                        },
                    },
                )

            version = request.query_params.get("version", config.model_default_version)

            # Load model (circuit breaker aplicado aqui)
            model, source = self.load_model(series_id, version)

            if isinstance(model, ZScoreFallback):
                anomaly = model.predict(float(value))
                model_version = "fallback"
            else:
                mlmodel: MLflowModel = model
                prediction = mlmodel.predict([[float(value)]])
                anomaly = (
                    bool(prediction[0])
                    if hasattr(prediction, "__getitem__")
                    else bool(prediction)
                )
                model_version = version

            response_data = {
                "anomaly": anomaly,
                "series_id": series_id,
                "model_version": model_version,
                "model_source": source,
                "timestamp": timestamp,
                "value": value,
                "processed_at": datetime.now(UTC).isoformat(),
            }

            logger.info(
                f"Prediction: series={series_id}, source={source}, anomaly={anomaly}"
            )
            return JSONResponse(response_data)

        except (ValueError, TypeError) as e:
            logger.error(f"Validation error: {e}")
            return JSONResponse(
                status_code=400, content={"error": f"Invalid input: {str(e)}"}
            )

        except Exception as e:
            logger.error(f"Prediction error: {e}", exc_info=True)
            return JSONResponse(
                status_code=500,
                content={"error": "Internal server error", "detail": str(e)},
            )

    async def _predict_batch(self, request: Request) -> JSONResponse:
        """Predição em batch para múltiplos pontos."""
        path = request.url.path
        parts = [p for p in path.split("/") if p]

        # Expected path: /predict/{series_id}/batch
        series_id = None
        if len(parts) >= 3 and parts[0] == "predict" and parts[-1] == "batch":
            series_id = parts[1]

        if not series_id:
            return JSONResponse(
                status_code=400,
                content={
                    "error": "series_id is required in path: /predict/{series_id}/batch"
                },
            )

        # Parse JSON with error handling
        try:
            body = await request.json()
        except Exception as e:
            logger.error(f"JSON parsing error: {e}", exc_info=True)
            return JSONResponse(
                status_code=400,
                content={
                    "error": "Invalid JSON in request body",
                    "detail": str(e),
                    "hint": "Ensure Content-Type: application/json and valid JSON body",
                },
            )

        try:
            data_points = body.get("data", [])

            if not data_points or not isinstance(data_points, list):
                return JSONResponse(
                    status_code=400,
                    content={
                        "error": "Missing or invalid 'data' field",
                        "expected": "List of objects with 'timestamp' and 'value'",
                    },
                )

            version = request.query_params.get("version", config.model_default_version)

            # Load model (circuit breaker aplicado aqui)
            model, source = self.load_model(series_id, version)

            results = []
            for point in data_points:
                timestamp = point.get("timestamp")
                value = point.get("value")

                if timestamp is None or value is None:
                    results.append(
                        {
                            "timestamp": timestamp,
                            "value": value,
                            "error": "Missing timestamp or value",
                        }
                    )
                    continue

                if isinstance(model, ZScoreFallback):
                    anomaly = model.predict(float(value))
                else:
                    mlmodel: MLflowModel = model
                    prediction = mlmodel.predict([[float(value)]])
                    anomaly = (
                        bool(prediction[0])
                        if hasattr(prediction, "__getitem__")
                        else bool(prediction)
                    )

                results.append(
                    {"timestamp": timestamp, "value": value, "anomaly": anomaly}
                )

            response_data = {
                "series_id": series_id,
                "model_version": version if source == "mlflow" else "fallback",
                "model_source": source,
                "total_points": len(data_points),
                "results": results,
                "processed_at": datetime.now(UTC).isoformat(),
            }

            logger.info(
                f"Batch prediction: series={series_id}, points={len(data_points)}, source={source}"
            )
            return JSONResponse(response_data)

        except (ValueError, TypeError) as e:
            logger.error(f"Validation error: {e}")
            return JSONResponse(
                status_code=400, content={"error": f"Invalid input: {str(e)}"}
            )

        except Exception as e:
            logger.error(f"Batch prediction error: {e}", exc_info=True)
            return JSONResponse(
                status_code=500,
                content={"error": "Internal server error", "detail": str(e)},
            )


@serve.deployment(
    autoscaling_config=config.get_autoscaling_config(),
    ray_actor_options={"num_cpus": 0},
)
class AnomalyDetector(AnomalyDetectorLogic):
    """Ray Serve deployment wrapper"""

    def __init__(self) -> None:
        super().__init__()
        # Inicia background recovery no event loop do Ray
        asyncio.create_task(self.start_background_tasks())

    async def __del__(self) -> None:
        """Cleanup ao destruir"""
        await self.stop_background_tasks()


# Entrypoint para Ray Serve
app = AnomalyDetector.bind()  # type: ignore[attr-defined]
