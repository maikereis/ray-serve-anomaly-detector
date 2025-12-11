"""
Tests para ZScoreFallback
"""

from src.fallback import ZScoreFallback


class TestZScoreFallback:
    """Testes do detector Z-score"""

    def test_initialization(self):
        """Testa inicialização com threshold padrão"""
        detector = ZScoreFallback()
        assert detector.threshold == 3.0
        assert detector.stats["mean"] == 0.0
        assert detector.stats["std"] == 1.0

    def test_custom_threshold(self):
        """Testa inicialização com threshold customizado"""
        detector = ZScoreFallback(threshold=2.5)
        assert detector.threshold == 2.5

    def test_update_stats(self):
        """Testa atualização de estatísticas"""
        detector = ZScoreFallback()
        new_stats = {"mean": 100.0, "std": 15.0}
        detector.update_stats(new_stats)

        assert detector.stats["mean"] == 100.0
        assert detector.stats["std"] == 15.0

    def test_predict_no_anomaly(self):
        """Testa predição sem anomalia (dentro de 3 std)"""
        detector = ZScoreFallback(threshold=3.0)
        detector.update_stats({"mean": 100.0, "std": 10.0})

        assert detector.predict(100.0) is False
        assert detector.predict(110.0) is False
        assert detector.predict(90.0) is False
        assert detector.predict(129.0) is False

    def test_predict_with_anomaly(self):
        """Testa predição com anomalia (fora de 3 std)"""
        detector = ZScoreFallback(threshold=3.0)
        detector.update_stats({"mean": 100.0, "std": 10.0})

        assert detector.predict(131.0) is True
        assert detector.predict(69.0) is True
        assert detector.predict(200.0) is True

    def test_predict_zero_std(self):
        """Testa comportamento com desvio padrão zero"""
        detector = ZScoreFallback()
        detector.update_stats({"mean": 100.0, "std": 0.0})

        assert detector.predict(100.0) is False
        assert detector.predict(200.0) is False

    def test_get_stats(self):
        """Testa retorno de estatísticas"""
        detector = ZScoreFallback()
        stats = {"mean": 50.0, "std": 5.0}
        detector.update_stats(stats)

        retrieved_stats = detector.get_stats()
        assert retrieved_stats == stats

        retrieved_stats["mean"] = 999.0
        assert detector.stats["mean"] == 50.0

    def test_predict_with_negative_values(self):
        """Test prediction with negative values"""
        detector = ZScoreFallback(threshold=3.0)
        detector.update_stats({"mean": -50.0, "std": 10.0})

        assert detector.predict(-50.0) is False
        assert detector.predict(-20.0) is False
        assert detector.predict(-100.0) is True

    def test_predict_boundary_values(self):
        """Test exact boundary values"""
        detector = ZScoreFallback(threshold=3.0)
        detector.update_stats({"mean": 100.0, "std": 10.0})

        assert detector.predict(130.0) is False
        assert detector.predict(130.1) is True

    def test_partial_stats_update(self):
        """Test updating only one stat"""
        detector = ZScoreFallback()
        detector.update_stats({"mean": 75.0})

        assert detector.stats["mean"] == 75.0
        assert detector.stats["std"] == 1.0
