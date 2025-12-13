"""
ASYNC Ray Serve - Anomaly Detection API
MLflow model loading runs in thread pool to avoid blocking event loop
"""

import asyncio
import logging
import os
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any, Protocol

import mlflow
from ray import serve
from ray.serve.metrics import Counter, Gauge, Histogram
from starlette.requests import Request
from starlette.responses import JSONResponse

from .async_cache import AsyncModelCache
from .async_circuit_breaker import AsyncCircuitBreaker
from .config import config
from .fallback import ZScoreFallback

logging.basicConfig(
    level=config.ray_logging_level,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class MLflowModel(Protocol):
    def predict(self, data: Sequence[Sequence[float]]) -> Sequence[Any]: ...


class AsyncAnomalyDetectorLogic:
    """
    Asynchronous anomaly detector with non-blocking MLflow operations.

    This implementation ensures:
     - Uses AsyncModelCache protected by asyncio.Lock
     - Uses AsyncCircuitBreaker protected by asyncio.Lock
     - MLflow model loading executed in a ThreadPoolExecutor to avoid - blocking the event loop
     - All asynchronous operations are properly awaited
    """

    def __init__(self) -> None:
        # MLflow config
        os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] = "0"
        os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] = "5"  # Increased to 5s

        mlflow.set_tracking_uri(config.mlflow_tracking_uri)
        self.client = mlflow.MlflowClient()
        self.fallback = ZScoreFallback(threshold=config.zscore_threshold)

        # Async cache
        cache_size = int(os.environ.get("MODEL_CACHE_SIZE", "50"))  # Increased default
        cache_ttl = float(os.environ.get("MODEL_CACHE_TTL", "7200"))  # 2 hours
        self.model_cache = AsyncModelCache(max_size=cache_size, ttl_seconds=cache_ttl)

        # Async circuit breaker
        cb_config = config.get_circuit_breaker_config()
        self.circuit_breaker = AsyncCircuitBreaker(
            name="mlflow",
            retry_interval=cb_config["retry_interval"],
            startup_retries=cb_config["startup_retries"],
            startup_delay=cb_config["startup_delay"],
            failure_threshold=cb_config["failure_threshold"],
        )

        # Thread pool for blocking MLflow operations
        self._executor = ThreadPoolExecutor(
            max_workers=4,  # Adjust based on CPU cores
            thread_name_prefix="mlflow_loader",
        )

        # Metrics
        self._init_metrics()
        self._metrics_task: asyncio.Task | None = None
        self._stop_metrics = False

        # Initialize asynchronously (will be called from async context)
        self._initialized = False

        logger.info(
            f"AsyncAnomalyDetector initializing - "
            f"Cache: {cache_size} models, TTL: {cache_ttl}s"
        )

    async def async_init(self) -> None:
        """Async initialization (call after __init__)"""
        if self._initialized:
            return

        # Create async wrapper for health check
        async def health_check_wrapper() -> bool:
            return await self._check_mlflow_health_async()

        # Async MLflow health check
        mlflow_available = await self.circuit_breaker.startup_with_retry(
            health_check_wrapper
        )

        if mlflow_available:
            logger.info(f"✅ MLflow available at {config.mlflow_tracking_uri}")
        else:
            logger.warning("⚠️ MLflow unavailable - using fallback")

        self._update_circuit_breaker_metrics()
        self._initialized = True

    def _init_metrics(self) -> None:
        """Initialize Ray Serve metrics"""
        self.request_counter = Counter(
            "anomaly_detector_requests_total",
            description="Total requests processed",
            tag_keys=("endpoint", "status", "model_source"),  # type: ignore[arg-type]
        )

        self.inference_latency = Histogram(
            "anomaly_detector_inference_latency_ms",
            description="Inference latency in ms",
            boundaries=[1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000],
            tag_keys=("series_id", "model_source", "endpoint"),  # type: ignore[arg-type]
        )

        self.anomalies_detected = Counter(
            "anomaly_detector_anomalies_total",
            description="Total anomalies detected",
            tag_keys=("series_id", "model_source"),  # type: ignore[arg-type]
        )

        self.circuit_breaker_state = Gauge(
            "anomaly_detector_circuit_breaker_state",
            description="Circuit breaker state (0=closed, 1=open, 2=half_open)",
            tag_keys=("service",),
        )

        self.circuit_breaker_failures = Counter(
            "anomaly_detector_circuit_breaker_failures_total",
            description="Total circuit breaker failures",
            tag_keys=("service",),
        )

        self.cache_hit_counter = Counter(
            "anomaly_detector_cache_hits_total",
            description="Model cache hits",
        )

        self.cache_miss_counter = Counter(
            "anomaly_detector_cache_misses_total",
            description="Model cache misses",
        )

        self.cache_size_gauge = Gauge(
            "anomaly_detector_cache_size",
            description="Current models in cache",
        )

        self.model_load_latency = Histogram(
            "anomaly_detector_model_load_latency_ms",
            description="Model loading latency in ms",
            boundaries=[100, 250, 500, 1000, 2500, 5000, 10000],
            tag_keys=("series_id", "cache_hit"),  # type: ignore[arg-type]
        )

        logger.info("✅ Metrics initialized")

    def _update_circuit_breaker_metrics(self) -> None:
        """Update circuit breaker and cache metrics"""
        state_map = {"closed": 0, "open": 1, "half_open": 2}
        state_value = state_map.get(self.circuit_breaker.state.value, -1)
        self.circuit_breaker_state.set(state_value, tags={"service": "mlflow"})

        cache_stats = self.model_cache.get_stats()
        self.cache_size_gauge.set(cache_stats["size"])

    async def _metrics_update_loop(self) -> None:
        """Periodic metrics update (every 5s)"""
        logger.info("Starting metrics update loop")

        while not self._stop_metrics:
            try:
                self._update_circuit_breaker_metrics()
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Metrics update error: {e}")
                await asyncio.sleep(5)

    async def _check_mlflow_health_async(self) -> bool:
        """
        Async MLflow health check (runs in thread pool).
        This prevents blocking the event loop during startup.
        """
        try:
            # Run blocking MLflow call in thread pool
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                self._executor,
                lambda: self.client.search_registered_models(max_results=1),
            )
            return True
        except Exception as e:
            logger.debug(f"MLflow health check failed: {e}")
            return False

    @property
    def mlflow_available(self) -> bool:
        return self.circuit_breaker.is_available

    async def start_background_tasks(self) -> None:
        """Start background tasks"""
        await self.circuit_breaker.start_background_recovery()

        self._stop_metrics = False
        self._metrics_task = asyncio.create_task(self._metrics_update_loop())
        logger.info("Background tasks started")

    async def stop_background_tasks(self) -> None:
        """Stop background tasks"""
        await self.circuit_breaker.stop_background_recovery()

        self._stop_metrics = True
        if self._metrics_task:
            self._metrics_task.cancel()
            try:
                await self._metrics_task
            except asyncio.CancelledError:
                pass

        # Shutdown thread pool
        self._executor.shutdown(wait=True)
        logger.info("Background tasks stopped")

    async def load_model(
        self, series_id: str, version: str | None = None
    ) -> tuple[MLflowModel | ZScoreFallback, str]:
        """
        Async model loading with thread pool for blocking MLflow operations.

        KEY FIX: MLflow model loading runs in ThreadPoolExecutor to avoid
        blocking the asyncio event loop, which causes request queue buildup.
        """
        load_start = time.time()
        version = version or config.model_default_version
        cache_key = f"{series_id}:{version}"

        # 1. Check cache (ASYNC)
        cached_model = await self.model_cache.get(cache_key)
        if cached_model is not None:
            self.cache_hit_counter.inc()
            load_time_ms = (time.time() - load_start) * 1000
            self.model_load_latency.observe(
                load_time_ms, tags={"series_id": series_id, "cache_hit": "true"}
            )
            logger.debug(f"✓ Model {cache_key} from cache ({load_time_ms:.1f}ms)")
            return cached_model, "mlflow"

        self.cache_miss_counter.inc()

        # 2. Check circuit breaker (ASYNC)
        if not await self.circuit_breaker.should_attempt():
            logger.debug(
                f"Circuit breaker {self.circuit_breaker.state.value}: using fallback"
            )
            self._update_circuit_breaker_metrics()
            return self.fallback, "fallback"

        # 3. Load from MLflow in thread pool
        try:
            model_name = f"{config.model_prefix}{series_id}"
            model_uri = f"models:/{model_name}/{version}"

            logger.info(f"Loading model {model_name}:{version} from MLflow...")

            # Run blocking MLflow load in thread pool
            loop = asyncio.get_running_loop()
            model = await loop.run_in_executor(
                self._executor, mlflow.pyfunc.load_model, model_uri
            )

            load_time_ms = (time.time() - load_start) * 1000
            logger.info(f"✓ Model loaded in {load_time_ms:.0f}ms, adding to cache")

            # Add to cache (ASYNC)
            await self.model_cache.put(cache_key, model)

            # Success
            await self.circuit_breaker.record_success()
            self._update_circuit_breaker_metrics()

            self.model_load_latency.observe(
                load_time_ms, tags={"series_id": series_id, "cache_hit": "false"}
            )

            return model, "mlflow"

        except mlflow.exceptions.MlflowException as e:
            # Model not found - not an MLflow failure
            if "RESOURCE_DOES_NOT_EXIST" in str(e) or "not found" in str(e).lower():
                logger.warning(f"⚠ Model {series_id} not found, using fallback")
                await self.circuit_breaker.record_success()
                self._update_circuit_breaker_metrics()
                return self.fallback, "fallback"

            # MLflow error
            logger.warning(f"⚠ MLflow error for {series_id}: {e}")
            await self.circuit_breaker.record_failure()
            self.circuit_breaker_failures.inc(tags={"service": "mlflow"})
            self._update_circuit_breaker_metrics()
            return self.fallback, "fallback"

        except Exception as e:
            logger.error(f"✗ Error loading model {series_id}: {e}")
            await self.circuit_breaker.record_failure()
            self.circuit_breaker_failures.inc(tags={"service": "mlflow"})
            self._update_circuit_breaker_metrics()
            return self.fallback, "fallback"

    async def __call__(self, request: Request) -> JSONResponse:
        """Main request handler"""
        path = request.url.path
        method = request.method

        # Health check
        if path in ["/-/healthz", "/health", "/healthz"]:
            if method != "GET":
                return JSONResponse(
                    status_code=405, content={"error": "Method not allowed, use GET"}
                )

            cb_status = self.circuit_breaker.get_status()
            cache_stats = self.model_cache.get_stats()

            return JSONResponse(
                {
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
            )

        # Cache stats
        if path in ["/cache", "/-/cache"]:
            if method != "GET":
                return JSONResponse(
                    status_code=405, content={"error": "Method not allowed, use GET"}
                )
            return JSONResponse(self.model_cache.get_stats())

        # Metrics info
        if path in ["/metrics", "/-/metrics"]:
            if method != "GET":
                return JSONResponse(
                    status_code=405, content={"error": "Method not allowed, use GET"}
                )
            return JSONResponse(
                {
                    "info": "Metrics exported via Ray's metrics port",
                    "hint": "Access at http://localhost:8080",
                }
            )

        # Root
        if path == "/":
            if method == "GET":
                cache_stats = self.model_cache.get_stats()
                return JSONResponse(
                    {
                        "service": "Async Ray Serve Anomaly Detector",
                        "version": "2.0.0-async",
                        "status": "ready",
                        "mlflow_available": self.circuit_breaker.is_available,
                        "circuit_breaker_state": self.circuit_breaker.state.value,
                        "cache": {
                            "size": cache_stats["size"],
                            "max_size": cache_stats["max_size"],
                            "hit_rate": cache_stats["hit_rate"],
                        },
                        "endpoints": {
                            "health": "GET /-/healthz",
                            "cache_stats": "GET /-/cache",
                            "predict_single": "POST /predict/{series_id}",
                            "predict_batch": "POST /predict/{series_id}/batch",
                        },
                    }
                )
            return JSONResponse(
                status_code=405, content={"error": "Method not allowed"}
            )

        # Predictions require POST
        if method != "POST":
            return JSONResponse(
                status_code=405,
                content={
                    "error": "Method not allowed",
                    "hint": "Use POST for predictions",
                },
            )

        # Route to batch or single
        if "/batch" in path:
            return await self._predict_batch(request)
        return await self._predict_single(request)

    async def _predict_single(self, request: Request) -> JSONResponse:
        """
        Single prediction handler with non-blocking inference.
        """

        path = request.url.path
        series_id = path.split("/")[-1]
        endpoint = "predict_single"
        model_source = "unknown"

        try:
            body = await request.json()
        except Exception as e:
            logger.error(f"JSON parse error: {e}")
            self.request_counter.inc(
                tags={
                    "endpoint": endpoint,
                    "status": "parse_error",
                    "model_source": "none",
                }
            )
            return JSONResponse(
                status_code=400, content={"error": "Invalid JSON", "detail": str(e)}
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
                    status_code=400, content={"error": "Missing required fields"}
                )

            # Validate value type
            try:
                float_value = float(value)
            except (TypeError, ValueError):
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
                        "error": "Invalid value type",
                        "detail": "Value must be numeric",
                    },
                )

            version = request.query_params.get("version", config.model_default_version)

            # Load model (ASYNC)
            model, model_source = await self.load_model(series_id, version)

            # Inference
            inference_start = time.time()

            if isinstance(model, ZScoreFallback):
                anomaly = model.predict(float_value)
                model_version = "fallback"

                inference_latency_ms = (time.time() - inference_start) * 1000

                logger.debug(
                    f"Fallback prediction for {series_id}: "
                    f"value={float_value:.2f}, anomaly={anomaly}, "
                    f"latency={inference_latency_ms:.2f}ms"
                )

            else:
                mlmodel: MLflowModel = model
                loop = asyncio.get_running_loop()

                # Create a function that captures the model and value
                # This function will be executed in a separate thread from the pool
                def run_prediction():
                    """
                    Execute ML model prediction in a thread pool worker.
                    """
                    return mlmodel.predict([[float_value]])

                prediction = await loop.run_in_executor(self._executor, run_prediction)

                anomaly = (
                    bool(prediction[0])
                    if hasattr(prediction, "__getitem__")
                    else bool(prediction)
                )
                model_version = version
                inference_latency_ms = (time.time() - inference_start) * 1000

                logger.debug(
                    f"MLflow prediction for {series_id}: "
                    f"value={float_value:.2f}, anomaly={anomaly}, "
                    f"latency={inference_latency_ms:.2f}ms, "
                    f"model_version={model_version}"
                )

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

            self.request_counter.inc(
                tags={
                    "endpoint": endpoint,
                    "status": "success",
                    "model_source": model_source,
                }
            )

            return JSONResponse(
                {
                    "anomaly": anomaly,
                    "series_id": series_id,
                    "model_version": model_version,
                    "model_source": model_source,
                    "timestamp": timestamp,
                    "value": value,
                    "inference_latency_ms": round(inference_latency_ms, 2),
                    "processed_at": datetime.now(UTC).isoformat(),
                }
            )

        except Exception as e:
            logger.error(f"Prediction error for {series_id}: {e}", exc_info=True)
            self.request_counter.inc(
                tags={
                    "endpoint": endpoint,
                    "status": "error",
                    "model_source": model_source,
                }
            )
            return JSONResponse(
                status_code=500, content={"error": "Internal error", "detail": str(e)}
            )

    async def _predict_batch(self, request: Request) -> JSONResponse:
        """
        Batch prediction handler with non-blocking inference.
        """
        start_time = time.time()
        path = request.url.path
        parts = [p for p in path.split("/") if p]
        endpoint = "predict_batch"
        model_source = "unknown"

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
                content={"error": "series_id required: /predict/{series_id}/batch"},
            )

        try:
            body = await request.json()
        except Exception as e:
            logger.error(f"JSON parse error: {e}")
            self.request_counter.inc(
                tags={
                    "endpoint": endpoint,
                    "status": "parse_error",
                    "model_source": "none",
                }
            )
            return JSONResponse(
                status_code=400, content={"error": "Invalid JSON", "detail": str(e)}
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
                    content={"error": "Missing or invalid 'data' field"},
                )

            version = request.query_params.get("version", config.model_default_version)

            # Load model once (ASYNC)
            model, model_source = await self.load_model(series_id, version)

            results = []
            total_anomalies = 0

            if isinstance(model, ZScoreFallback):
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

                    inference_start = time.time()
                    anomaly = model.predict(float(value))
                    inference_latency_ms = (time.time() - inference_start) * 1000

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

            else:
                mlmodel: MLflowModel = model
                valid_indices = []
                valid_values = []

                for i, point in enumerate(data_points):
                    timestamp = point.get("timestamp")
                    value = point.get("value")

                    if timestamp is not None and value is not None:
                        try:
                            float_value = float(value)
                            valid_indices.append(i)
                            valid_values.append([float_value])
                        except (TypeError, ValueError):
                            pass

                predictions = []
                if valid_values:
                    inference_start = time.time()
                    loop = asyncio.get_running_loop()

                    def run_batch_prediction():
                        """
                        Runs in a separate thread to avoid blocking the event loop.
                        """
                        return mlmodel.predict(valid_values)

                    predictions = await loop.run_in_executor(
                        self._executor, run_batch_prediction
                    )

                    inference_latency_ms = (time.time() - inference_start) * 1000

                    logger.debug(
                        f"Batch prediction for {series_id}: {len(valid_values)} points "
                        f"in {inference_latency_ms:.1f}ms "
                        f"({inference_latency_ms / len(valid_values):.1f}ms per point)"
                    )

                    avg_latency_per_point = inference_latency_ms / len(valid_values)
                    for _ in valid_values:
                        self.inference_latency.observe(
                            avg_latency_per_point,
                            tags={
                                "series_id": series_id,
                                "model_source": model_source,
                                "endpoint": endpoint,
                            },
                        )

                prediction_map = {}
                for idx, pred in zip(valid_indices, predictions, strict=True):
                    anomaly = (
                        bool(pred[0]) if hasattr(pred, "__getitem__") else bool(pred)
                    )
                    prediction_map[idx] = anomaly
                    if anomaly:
                        total_anomalies += 1

                for i, point in enumerate(data_points):
                    timestamp = point.get("timestamp")
                    value = point.get("value")

                    if i in prediction_map:
                        results.append(
                            {
                                "timestamp": timestamp,
                                "value": value,
                                "anomaly": prediction_map[i],
                            }
                        )
                    else:
                        results.append(
                            {
                                "timestamp": timestamp,
                                "value": value,
                                "error": "Missing or invalid timestamp/value",
                            }
                        )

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

            return JSONResponse(
                {
                    "series_id": series_id,
                    "model_version": version
                    if model_source == "mlflow"
                    else "fallback",
                    "model_source": model_source,
                    "total_points": len(data_points),
                    "total_anomalies": total_anomalies,
                    "total_latency_ms": round(total_latency_ms, 2),
                    "results": results,
                    "processed_at": datetime.now(UTC).isoformat(),
                }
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
                status_code=500, content={"error": "Internal error", "detail": str(e)}
            )


@serve.deployment(
    autoscaling_config=config.get_autoscaling_config(),
    ray_actor_options={"num_cpus": 0},
)
class AsyncAnomalyDetector(AsyncAnomalyDetectorLogic):
    """Ray Serve deployment wrapper with async initialization"""

    def __init__(self) -> None:
        super().__init__()

    async def __aenter__(self) -> "AsyncAnomalyDetector":
        """Called when deployment starts"""
        await self.async_init()
        await self.start_background_tasks()
        return self

    async def __aexit__(self, *args: Any) -> None:
        """Called when deployment stops"""
        await self.stop_background_tasks()


# Ray Serve entrypoint
app = AsyncAnomalyDetector.bind()  # type: ignore[attr-defined]
