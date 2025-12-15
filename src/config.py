"""
RayServe Application Settings
"""

from typing import Any

from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    """Centralized settings with Pydantic validation"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # MLflow
    mlflow_tracking_uri: str = "http://mlflow:5000"

    # Ray Serve
    ray_serve_host: str = "0.0.0.0"
    ray_serve_port: int = 8000

    # Logging
    ray_logging_level: str = "INFO"

    # Model
    model_prefix: str = "model_od_"
    model_default_version: str = "Production"

    # Fallback
    zscore_threshold: float = 3.0

    # Autoscaling
    min_replicas: int = 4
    max_replicas: int = 10
    target_ongoing_requests: int = 25  # Scale when >25 req/replica
    max_ongoing_requests: int = 50  # Max 50 concurrent per replica

    autoscaling_upscale_delay_s: float = 5.0  # React quickly to load increases
    autoscaling_downscale_delay_s: float = 300.0  # Be conservative about scaling down
    autoscaling_upscaling_factor: float = 1.2  # React faster to changes

    # Circuit Breaker
    circuit_breaker_retry_interval: float = 30.0  # Seconds between attempts when OPEN
    circuit_breaker_startup_retries: int = 5  # Attempts at startup
    circuit_breaker_startup_delay: float = 2.0  # Initial delay (exponential backoff)
    circuit_breaker_failure_threshold: int = 3  # Consecutive failures to open

    # Model Cache
    model_cache_size: int = 50  # Number of cached models
    model_cache_ttl: float = 7200.0  # TTL in seconds (2 hours)

    def get_autoscaling_config(self) -> dict[str, Any]:
        """Returns autoscaling configuration with advanced parameters."""
        return {
            "min_replicas": self.min_replicas,
            "max_replicas": self.max_replicas,
            "target_ongoing_requests": self.target_ongoing_requests,
            "max_ongoing_requests": self.max_ongoing_requests,
            "upscale_delay_s": self.autoscaling_upscale_delay_s,
            "downscale_delay_s": self.autoscaling_downscale_delay_s,
            "upscaling_factor": self.autoscaling_upscaling_factor,
        }

    ray_serve_queue_length_response_deadline_s: float = 0.05

    def get_ray_serve_config(self) -> dict[str, Any]:
        """Returns RayServe configuration."""
        return {
            "host": self.ray_serve_host,
            "port": self.ray_serve_port,
        }

    def get_circuit_breaker_config(self) -> dict[str, Any]:
        """Returns the circuit breaker configuration."""
        return {
            "retry_interval": self.circuit_breaker_retry_interval,
            "startup_retries": self.circuit_breaker_startup_retries,
            "startup_delay": self.circuit_breaker_startup_delay,
            "failure_threshold": self.circuit_breaker_failure_threshold,
        }

    def get_cache_config(self) -> dict[str, Any]:
        """Returns the model cache configuration."""
        return {
            "max_size": self.model_cache_size,
            "ttl_seconds": self.model_cache_ttl,
        }


# Singleton instance
config = Config()
