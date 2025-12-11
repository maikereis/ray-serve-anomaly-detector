"""
Fallback Z-Score Anomaly Detector
"""

import logging

logger = logging.getLogger(__name__)


class ZScoreFallback:
    """
    Detector Z-score simples para quando modelo não existe no MLflow.

    Em produção, as estatísticas devem vir de:
    - Cache (Redis)
    - Database (PostgreSQL)
    - Sistema de feature store
    """

    def __init__(self, threshold: float = 3.0):
        """
        Args:
            threshold: Limiar Z-score para detecção de anomalia
        """
        self.threshold = threshold

        # TODO: Em produção, buscar de cache/DB
        # Exemplo: self.stats = redis_client.hgetall(f"stats:{series_id}")
        self.stats = {"mean": 0.0, "std": 1.0}
        logger.info(f"ZScoreFallback initialized with threshold={threshold}")

    def update_stats(self, stats: dict[str, float]) -> None:
        """
        Atualiza estatísticas do detector.

        Args:
            stats: Dict com 'mean' e 'std'
        """
        self.stats.update(stats)
        logger.debug(f"Stats updated: {self.stats}")

    def predict(self, value: float) -> bool:
        """
        Detecta se valor é anomalia usando Z-score.

        Args:
            value: Valor a ser analisado

        Returns:
            True se anomalia detectada, False caso contrário
        """
        # Proteção contra divisão por zero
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
        """Retorna estatísticas atuais"""
        return self.stats.copy()
