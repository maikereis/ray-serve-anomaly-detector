"""
Configurações do Ray Serve Application
"""

from typing import Any

from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    """Configurações centralizadas com validação Pydantic"""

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
    min_replicas: int = 2  # Começa com 2 replicas
    max_replicas: int = 10
    target_ongoing_requests: int = 10  # Scale quando > 10 req/replica

    # Circuit Breaker
    circuit_breaker_retry_interval: float = (
        30.0  # segundos entre tentativas quando OPEN
    )
    circuit_breaker_startup_retries: int = 5  # tentativas no startup
    circuit_breaker_startup_delay: float = 2.0  # delay inicial (backoff exponencial)
    circuit_breaker_failure_threshold: int = 3  # falhas consecutivas para abrir

    # Model Cache - NOVO
    model_cache_size: int = 10  # Número de modelos em cache
    model_cache_ttl: float = 3600.0  # TTL em segundos (1 hora)

    def get_autoscaling_config(self) -> dict[str, Any]:
        """Retorna configuração de autoscaling"""
        return {
            "min_replicas": self.min_replicas,
            "max_replicas": self.max_replicas,
            "target_ongoing_requests": self.target_ongoing_requests,
        }

    def get_ray_serve_config(self) -> dict[str, Any]:
        """Retorna configuração do Ray Serve"""
        return {
            "host": self.ray_serve_host,
            "port": self.ray_serve_port,
        }

    def get_circuit_breaker_config(self) -> dict[str, Any]:
        """Retorna configuração do circuit breaker"""
        return {
            "retry_interval": self.circuit_breaker_retry_interval,
            "startup_retries": self.circuit_breaker_startup_retries,
            "startup_delay": self.circuit_breaker_startup_delay,
            "failure_threshold": self.circuit_breaker_failure_threshold,
        }

    def get_cache_config(self) -> dict[str, Any]:
        """Retorna configuração do cache de modelos"""
        return {
            "max_size": self.model_cache_size,
            "ttl_seconds": self.model_cache_ttl,
        }


# Singleton instance
config = Config()
