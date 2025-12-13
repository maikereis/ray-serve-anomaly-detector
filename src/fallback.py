"""
Fallback Z-Score Anomaly Detector
"""

import logging

logger = logging.getLogger(__name__)


class ZScoreFallback:
    """
    Simple Z-score detector for when a model does not exist in MLflow.

    In production, statistics should come from:

    - Cache (Redis)

    - Database (PostgreSQL)

    - Feature store system
    """

    def __init__(self, threshold: float = 3.0):
        """
        Args:
            threshold: Limiar Z-score para detecção de anomalia
        """
        self.threshold = threshold

        # TODO: In production, retrieve from cache/DB
        # Example: self.stats = redis_client.hgetall(f"stats:{series_id}")
        self.stats = {"mean": 0.0, "std": 1.0}
        logger.info(f"ZScoreFallback initialized with threshold={threshold}")

    def update_stats(self, stats: dict[str, float]) -> None:
        """
        Update detector statistics.

        Args:

            stats: Dict with 'mean' and 'std'
        """
        self.stats.update(stats)
        logger.debug(f"Stats updated: {self.stats}")

    def predict(self, value: float) -> bool:
        """
        Detects if a value is an anomaly using a Z-score.

        Args:

            value: Value to be analyzed

        Returns:

            True if anomaly detected, False otherwise
        """
        # Protection against division by zero
        if self.stats["std"] == 0:
            logger.warning("Standard deviation is zero, cannot compute Z-score")
            return False

        z_score = abs((value - self.stats["mean"]) / self.stats["std"])
        is_anomaly = z_score > self.threshold

        logger.debug(
            f"Z-score={z_score:.2f}, threshold={self.threshold}, anomaly={is_anomaly}"
        )

        return is_anomaly

    def get_stats(self) -> dict[str, float]:
        """Returns current statistics."""
        return self.stats.copy()
