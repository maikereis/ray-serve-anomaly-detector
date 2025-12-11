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
    min_replicas: int = 1
    max_replicas: int = 10
    target_ongoing_requests: int = 5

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


# Singleton instance
config = Config()
