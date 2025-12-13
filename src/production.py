"""
Ray Serve - Anomaly Detection API
Production-ready deployment com MLflow integration, circuit breaker e métricas
"""

import asyncio
import logging
import os
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Protocol

import mlflow
from ray import serve
from ray.serve.metrics import Counter, Gauge, Histogram
from starlette.requests import Request
from starlette.responses import JSONResponse

from .cache import Cache, ModelCache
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
    Implementa circuit breaker, cache de modelos e métricas de observabilidade.
    """

    def __init__(self) -> None:
        """Inicializa detector, cache, cliente MLflow e métricas"""
        # Desabilitar retries do MLflow ANTES de qualquer operação
        os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] = "0"
        os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] = "2"

        mlflow.set_tracking_uri(config.mlflow_tracking_uri)
        self.client = mlflow.MlflowClient()
        self.fallback = ZScoreFallback(threshold=config.zscore_threshold)

        # Cache de modelos (NOVO)
        cache_size = int(os.environ.get("MODEL_CACHE_SIZE", "10"))
        cache_ttl = float(os.environ.get("MODEL_CACHE_TTL", "3600"))
        self.model_cache: Cache = ModelCache(max_size=cache_size, ttl_seconds=cache_ttl)

        # Circuit breaker com recovery
        cb_config = config.get_circuit_breaker_config()
        self.circuit_breaker = CircuitBreaker(
            name="mlflow",
            retry_interval=cb_config["retry_interval"],
            startup_retries=cb_config["startup_retries"],
            startup_delay=cb_config["startup_delay"],
            failure_threshold=cb_config["failure_threshold"],
        )

        # Inicializar métricas customizadas
        self._init_metrics()

        # Task de atualização periódica de métricas
        self._metrics_task: asyncio.Task[None] | None = None
        self._stop_metrics = False

        # Tenta conectar ao MLflow com retry
        mlflow_available = self.circuit_breaker.startup_with_retry(
            self._check_mlflow_health
        )

        if mlflow_available:
            logger.info(
                f"✅ MLflow available at {config.mlflow_tracking_uri} - "
                f"Models will be cached (size={cache_size}, ttl={cache_ttl}s)"
            )
        else:
            logger.warning(
                f"⚠️ MLflow unavailable at {config.mlflow_tracking_uri} - "
                f"Circuit breaker OPEN, will retry every {cb_config['retry_interval']}s"
            )

        # Atualização inicial das métricas
        self._update_circuit_breaker_metrics()

        logger.info(
            f"AnomalyDetector initialized - "
            f"MLflow: {config.mlflow_tracking_uri}, "
            f"Cache: {cache_size} models, "
            f"Autoscaling: {config.min_replicas}-{config.max_replicas} replicas"
        )

    def _init_metrics(self) -> None:
        """Inicializa métricas customizadas do Ray Serve"""
        # Counter: Total de requisições por endpoint e status
        self.request_counter = Counter(
            "anomaly_detector_requests_total",
            description="Total number of requests processed",
            tag_keys=("endpoint", "status", "model_source"),  # type: ignore[arg-type]
        )

        # Histogram: Latência de inferência em milissegundos
        self.inference_latency = Histogram(
            "anomaly_detector_inference_latency_ms",
            description="Inference latency in milliseconds",
            boundaries=[1, 5, 10, 50, 100, 500, 1000, 5000],
            tag_keys=("series_id", "model_source", "endpoint"),  # type: ignore[arg-type]
        )

        # Counter: Anomalias detectadas
        self.anomalies_detected = Counter(
            "anomaly_detector_anomalies_total",
            description="Total number of anomalies detected",
            tag_keys=("series_id", "model_source"),  # type: ignore[arg-type]
        )

        # Gauge: Estado do circuit breaker
        self.circuit_breaker_state = Gauge(
            "anomaly_detector_circuit_breaker_state",
            description="Circuit breaker state (0=closed, 1=open, 2=half_open)",
            tag_keys=("service",),
        )

        # Counter: Falhas do circuit breaker
        self.circuit_breaker_failures = Counter(
            "anomaly_detector_circuit_breaker_failures_total",
            description="Total number of circuit breaker failures",
            tag_keys=("service",),
        )

        # Métricas de cache (NOVO)
        self.cache_hit_counter = Counter(
            "anomaly_detector_cache_hits_total",
            description="Total number of model cache hits",
        )

        self.cache_miss_counter = Counter(
            "anomaly_detector_cache_misses_total",
            description="Total number of model cache misses",
        )

        self.cache_size_gauge = Gauge(
            "anomaly_detector_cache_size",
            description="Current number of models in cache",
        )

        logger.info("✅ Metrics initialized and registered successfully")
        logger.info(f"   - request_counter: {self.request_counter}")
        logger.info(f"   - inference_latency: {self.inference_latency}")
        logger.info(f"   - anomalies_detected: {self.anomalies_detected}")
        logger.info(f"   - circuit_breaker_state: {self.circuit_breaker_state}")
        logger.info(f"   - circuit_breaker_failures: {self.circuit_breaker_failures}")

    def _update_circuit_breaker_metrics(self) -> None:
        """Atualiza métricas do circuit breaker e cache"""
        # Circuit breaker
        state_map = {"closed": 0, "open": 1, "half_open": 2}
        state_value = state_map.get(self.circuit_breaker.state.value, -1)
        self.circuit_breaker_state.set(state_value, tags={"service": "mlflow"})

        # Cache
        cache_stats = self.model_cache.get_stats()
        self.cache_size_gauge.set(cache_stats["size"])

        logger.debug(
            f"Metrics updated: cb_state={self.circuit_breaker.state.value}, "
            f"cache_size={cache_stats['size']}/{cache_stats['max_size']}, "
            f"hit_rate={cache_stats['hit_rate']}"
        )

    async def _metrics_update_loop(self) -> None:
        """
        Loop de atualização periódica de métricas.
        Garante que o Gauge do circuit breaker seja sempre reportado ao Prometheus.
        """
        logger.info("Starting metrics update loop (interval: 5s)")

        while not self._stop_metrics:
            try:
                # Atualiza métricas do circuit breaker
                self._update_circuit_breaker_metrics()

                # Aguarda 5 segundos antes da próxima atualização
                await asyncio.sleep(5)

            except asyncio.CancelledError:
                logger.info("Metrics update loop cancelled")
                break
            except Exception as e:
                logger.error(f"Error in metrics update loop: {e}", exc_info=True)
                await asyncio.sleep(5)  # Continue mesmo com erro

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
        """Inicia tasks de background (recovery do circuit breaker + atualização de métricas)"""
        # Inicia recovery do circuit breaker
        await self.circuit_breaker.start_background_recovery()

        # Inicia loop de atualização de métricas
        self._stop_metrics = False
        self._metrics_task = asyncio.create_task(self._metrics_update_loop())
        logger.info(
            "Background tasks started: circuit breaker recovery + metrics update"
        )

    async def stop_background_tasks(self) -> None:
        """Para tasks de background"""
        # Para recovery do circuit breaker
        await self.circuit_breaker.stop_background_recovery()

        # Para loop de métricas
        self._stop_metrics = True
        if self._metrics_task:
            self._metrics_task.cancel()
            try:
                await self._metrics_task
            except asyncio.CancelledError:
                pass

        logger.info("Background tasks stopped")

    def load_model(
        self, series_id: str, version: str | None = None
    ) -> tuple[MLflowModel | ZScoreFallback, str]:
        """
        Carrega modelo do MLflow Registry ou usa fallback.
        Circuit breaker gerencia disponibilidade e recovery.
        """
        version = version or config.model_default_version
        cache_key = f"{series_id}:{version}"

        # 1. Tenta buscar no cache primeiro
        cached_model = self.model_cache.get(cache_key)
        if cached_model is not None:
            self.cache_hit_counter.inc()
            logger.debug(f"✓ Model {cache_key} loaded from cache")
            return cached_model, "mlflow"

        self.cache_miss_counter.inc()

        # 2. Circuit breaker verifica se deve tentar MLflow
        if not self.circuit_breaker.should_attempt():
            logger.debug(
                f"Circuit breaker {self.circuit_breaker.state.value}: "
                f"routing {series_id} to fallback"
            )
            self._update_circuit_breaker_metrics()
            return self.fallback, "fallback"

        # 3. Carrega do MLflow e adiciona ao cache
        try:
            model_name = f"{config.model_prefix}{series_id}"
            model_uri = f"models:/{model_name}/{version}"

            logger.info(f"Loading model {model_name}:{version} from MLflow...")
            load_start = time.time()

            model = mlflow.pyfunc.load_model(model_uri)

            load_time = time.time() - load_start
            logger.info(f"✓ Model loaded in {load_time:.2f}s, adding to cache")

            # Adiciona ao cache
            self.model_cache.put(cache_key, model)

            # Sucesso - registra no circuit breaker
            self.circuit_breaker.record_success()
            self._update_circuit_breaker_metrics()
            logger.info(f"✓ Loaded model {model_name}:{version} from MLflow")
            return model, "mlflow"

        except mlflow.exceptions.MlflowException as e:
            # Modelo não encontrado - NÃO é falha do MLflow
            if "RESOURCE_DOES_NOT_EXIST" in str(e) or "not found" in str(e).lower():
                logger.warning(f"⚠ Model {series_id} not found, using fallback")
                # Registra sucesso porque MLflow respondeu corretamente
                self.circuit_breaker.record_success()
                self._update_circuit_breaker_metrics()
                return self.fallback, "fallback"

            # Outra falha do MLflow - registra no circuit breaker
            logger.warning(f"⚠ MLflow error for {series_id}: {e}")
            self.circuit_breaker.record_failure()
            self.circuit_breaker_failures.inc(tags={"service": "mlflow"})
            self._update_circuit_breaker_metrics()
            return self.fallback, "fallback"

        except Exception as e:
            # Falha de conexão ou erro inesperado
            logger.error(f"✗ Error loading model {series_id}: {e}")
            self.circuit_breaker.record_failure()
            self.circuit_breaker_failures.inc(tags={"service": "mlflow"})
            self._update_circuit_breaker_metrics()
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
            cache_stats = self.model_cache.get_stats()

            health_status = {
                "status": "healthy",
                "mlflow_available": self.circuit_breaker.is_available,
                "circuit_breaker": {
                    "state": cb_status["state"],
                    "failure_count": cb_status["failure_count"],
                },
                "model_cache": {
                    "size": cache_stats["size"],
                    "max_size": cache_stats["max_size"],
                    "hit_rate": cache_stats["hit_rate"],
                },
                "timestamp": datetime.now(UTC).isoformat(),
            }
            return JSONResponse(health_status)

        # Cache stats endpoint (NOVO)
        if path in ["/cache", "/-/cache"]:
            if method != "GET":
                return JSONResponse(
                    status_code=405, content={"error": "Method not allowed, use GET"}
                )
            return JSONResponse(self.model_cache.get_stats())

        # Metrics endpoint (GET only)
        if path in ["/metrics", "/-/metrics"]:
            if method != "GET":
                return JSONResponse(
                    status_code=405, content={"error": "Method not allowed, use GET"}
                )
            return JSONResponse(
                {
                    "info": "Metrics are exported via Ray's metrics port",
                    "hint": "Access metrics at http://localhost:8080 (Ray metrics port)",
                    "available_metrics": [
                        "anomaly_detector_requests_total",
                        "anomaly_detector_inference_latency_ms",
                        "anomaly_detector_anomalies_total",
                        "anomaly_detector_circuit_breaker_state",
                        "anomaly_detector_circuit_breaker_failures_total",
                        "anomaly_detector_cache_hits_total",
                        "anomaly_detector_cache_misses_total",
                        "anomaly_detector_cache_size",
                    ],
                }
            )

        # Root endpoint
        if path == "/":
            if method == "GET":
                cache_stats = self.model_cache.get_stats()
                return JSONResponse(
                    {
                        "service": "Ray Serve Anomaly Detector",
                        "version": "1.1.0",
                        "mlflow_available": self.circuit_breaker.is_available,
                        "circuit_breaker_state": self.circuit_breaker.state.value,
                        "cache": {
                            "enabled": True,
                            "size": cache_stats["size"],
                            "max_size": cache_stats["max_size"],
                            "hit_rate": cache_stats["hit_rate"],
                        },
                        "endpoints": {
                            "health": "GET /-/healthz",
                            "cache_stats": "GET /-/cache",
                            "metrics": "GET /metrics",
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
        """Predição individual com métricas de latência."""
        path = request.url.path
        series_id = path.split("/")[-1]
        endpoint = "predict_single"
        model_source = "unknown"
        status = "error"

        # Parse JSON with error handling
        try:
            body = await request.json()
        except Exception as e:
            logger.error(f"JSON parsing error: {e}", exc_info=True)
            self.request_counter.inc(
                tags={
                    "endpoint": endpoint,
                    "status": "parse_error",
                    "model_source": "none",
                }
            )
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
                self.request_counter.inc(
                    tags={
                        "endpoint": endpoint,
                        "status": "validation_error",
                        "model_source": "none",
                    }
                )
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

            # Load model (com cache)
            model, model_source = self.load_model(series_id, version)

            # Medir tempo de inferência
            inference_start = time.time()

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

            inference_latency_ms = (time.time() - inference_start) * 1000

            # Registrar métricas
            self.inference_latency.observe(
                inference_latency_ms,
                tags={
                    "series_id": series_id,
                    "model_source": model_source,
                    "endpoint": endpoint,
                },
            )

            if anomaly:
                self.anomalies_detected.inc(
                    tags={"series_id": series_id, "model_source": model_source}
                )

            status = "success"
            self.request_counter.inc(
                tags={
                    "endpoint": endpoint,
                    "status": status,
                    "model_source": model_source,
                }
            )

            response_data = {
                "anomaly": anomaly,
                "series_id": series_id,
                "model_version": model_version,
                "model_source": model_source,
                "timestamp": timestamp,
                "value": value,
                "inference_latency_ms": round(inference_latency_ms, 2),
                "processed_at": datetime.now(UTC).isoformat(),
            }

            logger.info(
                f"Prediction: series={series_id}, source={model_source}, "
                f"anomaly={anomaly}, latency={inference_latency_ms:.2f}ms"
            )
            return JSONResponse(response_data)

        except (ValueError, TypeError) as e:
            logger.error(f"Validation error: {e}")
            self.request_counter.inc(
                tags={
                    "endpoint": endpoint,
                    "status": "validation_error",
                    "model_source": model_source,
                }
            )
            return JSONResponse(
                status_code=400, content={"error": f"Invalid input: {str(e)}"}
            )

        except Exception as e:
            logger.error(f"Prediction error: {e}", exc_info=True)
            self.request_counter.inc(
                tags={
                    "endpoint": endpoint,
                    "status": "error",
                    "model_source": model_source,
                }
            )
            return JSONResponse(
                status_code=500,
                content={"error": "Internal server error", "detail": str(e)},
            )

    async def _predict_batch(self, request: Request) -> JSONResponse:
        """Predição em batch para múltiplos pontos."""
        start_time = time.time()
        path = request.url.path
        parts = [p for p in path.split("/") if p]
        endpoint = "predict_batch"
        model_source = "unknown"

        # Expected path: /predict/{series_id}/batch
        series_id = None
        if len(parts) >= 3 and parts[0] == "predict" and parts[-1] == "batch":
            series_id = parts[1]

        if not series_id:
            self.request_counter.inc(
                tags={
                    "endpoint": endpoint,
                    "status": "validation_error",
                    "model_source": "none",
                }
            )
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
            self.request_counter.inc(
                tags={
                    "endpoint": endpoint,
                    "status": "parse_error",
                    "model_source": "none",
                }
            )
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
                self.request_counter.inc(
                    tags={
                        "endpoint": endpoint,
                        "status": "validation_error",
                        "model_source": "none",
                    }
                )
                return JSONResponse(
                    status_code=400,
                    content={
                        "error": "Missing or invalid 'data' field",
                        "expected": "List of objects with 'timestamp' and 'value'",
                    },
                )

            version = request.query_params.get("version", config.model_default_version)

            # Load model (com cache - carrega uma vez só)
            model, model_source = self.load_model(series_id, version)

            results = []
            total_anomalies = 0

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

                # Medir tempo de inferência individual
                inference_start = time.time()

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

                inference_latency_ms = (time.time() - inference_start) * 1000

                # Registrar métrica de latência para cada ponto
                self.inference_latency.observe(
                    inference_latency_ms,
                    tags={
                        "series_id": series_id,
                        "model_source": model_source,
                        "endpoint": endpoint,
                    },
                )

                if anomaly:
                    total_anomalies += 1

                results.append(
                    {"timestamp": timestamp, "value": value, "anomaly": anomaly}
                )

            # Registrar anomalias detectadas no batch
            if total_anomalies > 0:
                for _ in range(total_anomalies):
                    self.anomalies_detected.inc(
                        tags={"series_id": series_id, "model_source": model_source}
                    )

            self.request_counter.inc(
                tags={
                    "endpoint": endpoint,
                    "status": "success",
                    "model_source": model_source,
                }
            )

            total_latency_ms = (time.time() - start_time) * 1000

            response_data = {
                "series_id": series_id,
                "model_version": version if model_source == "mlflow" else "fallback",
                "model_source": model_source,
                "total_points": len(data_points),
                "total_anomalies": total_anomalies,
                "total_latency_ms": round(total_latency_ms, 2),
                "results": results,
                "processed_at": datetime.now(UTC).isoformat(),
            }

            logger.info(
                f"Batch prediction: series={series_id}, points={len(data_points)}, "
                f"anomalies={total_anomalies}, source={model_source}, "
                f"latency={total_latency_ms:.2f}ms"
            )
            return JSONResponse(response_data)

        except (ValueError, TypeError) as e:
            logger.error(f"Validation error: {e}")
            self.request_counter.inc(
                tags={
                    "endpoint": endpoint,
                    "status": "validation_error",
                    "model_source": model_source,
                }
            )
            return JSONResponse(
                status_code=400, content={"error": f"Invalid input: {str(e)}"}
            )

        except Exception as e:
            logger.error(f"Batch prediction error: {e}", exc_info=True)
            self.request_counter.inc(
                tags={
                    "endpoint": endpoint,
                    "status": "error",
                    "model_source": model_source,
                }
            )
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
