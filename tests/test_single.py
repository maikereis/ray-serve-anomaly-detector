"""
Tests para Single Prediction Endpoint
"""

import json
from unittest.mock import AsyncMock, Mock, patch

import mlflow.exceptions
import pytest
from starlette.datastructures import QueryParams

from src.production import AnomalyDetectorLogic


class TestSinglePrediction:
    """Testes do endpoint de predição individual"""

    @pytest.fixture
    def detector(self):
        """Fixture do detector"""
        return AnomalyDetectorLogic()

    def test_initialization(self, detector):
        """Testa inicialização do detector"""
        assert detector is not None
        assert detector.fallback is not None
        assert detector.fallback.threshold == 3.0
        assert detector.client is not None

    @pytest.mark.asyncio
    async def test_health_check_endpoints(self, detector):
        """Testa todos os endpoints de health check"""
        health_paths = ["/-/healthz", "/health", "/healthz"]

        for path in health_paths:
            request = Mock()
            request.url.path = path
            request.method = "GET"

            response = await detector(request)
            assert response.status_code == 200

            body = json.loads(response.body)
            assert body["status"] == "healthy"
            assert "timestamp" in body

    @pytest.mark.asyncio
    async def test_predict_missing_fields(self, detector):
        """Testa request sem campos obrigatórios"""
        request = Mock()
        request.url.path = "/predict/series_001"
        request.method = "POST"
        request.json = AsyncMock(return_value={"timestamp": "2024-01-01T00:00:00Z"})
        request.query_params = QueryParams()

        response = await detector(request)
        assert response.status_code == 400

        body = json.loads(response.body)
        assert "error" in body
        assert "required" in body

    @pytest.mark.asyncio
    async def test_predict_missing_timestamp(self, detector):
        """Testa request sem timestamp"""
        request = Mock()
        request.url.path = "/predict/series_001"
        request.method = "POST"
        request.json = AsyncMock(return_value={"value": 100.0})
        request.query_params = QueryParams()

        response = await detector(request)
        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_predict_invalid_value_type(self, detector):
        """Testa valor inválido (não numérico)"""
        request = Mock()
        request.url.path = "/predict/series_001"
        request.method = "POST"
        request.json = AsyncMock(
            return_value={"timestamp": "2024-01-01T00:00:00Z", "value": "invalid"}
        )
        request.query_params = QueryParams()

        with patch.object(detector, "load_model") as mock_load:
            mock_load.return_value = (detector.fallback, "fallback")

            response = await detector(request)
            assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_malformed_json_request(self, detector):
        """Testa tratamento de JSON malformado"""
        request = Mock()
        request.url.path = "/predict/series_001"
        request.method = "POST"
        request.json = AsyncMock(side_effect=ValueError("Invalid JSON"))
        request.query_params = QueryParams()

        response = await detector(request)
        assert response.status_code == 400

        body = json.loads(response.body)
        assert "error" in body
        assert "Invalid JSON" in body["error"]

    @pytest.mark.asyncio
    async def test_predict_with_fallback(self, detector):
        """Testa predição usando fallback (modelo não existe)"""
        request = Mock()
        request.url.path = "/predict/series_999"
        request.method = "POST"
        request.json = AsyncMock(
            return_value={"timestamp": "2024-01-01T00:00:00Z", "value": 100.0}
        )
        request.query_params = QueryParams()

        with patch.object(detector, "load_model") as mock_load:
            mock_load.return_value = (detector.fallback, "fallback")

            response = await detector(request)
            assert response.status_code == 200

            body = json.loads(response.body)
            assert body["model_source"] == "fallback"
            assert "anomaly" in body
            assert body["series_id"] == "series_999"
            assert body["value"] == 100.0

    @pytest.mark.asyncio
    async def test_predict_with_mlflow_model(self, detector):
        """Testa predição usando modelo do MLflow"""
        request = Mock()
        request.url.path = "/predict/series_001"
        request.method = "POST"
        request.json = AsyncMock(
            return_value={"timestamp": "2024-01-01T00:00:00Z", "value": 100.0}
        )
        request.query_params = QueryParams({"version": "Production"})

        mock_model = Mock()
        mock_model.predict = Mock(return_value=[False])

        with patch.object(detector, "load_model") as mock_load:
            mock_load.return_value = (mock_model, "mlflow")

            response = await detector(request)
            assert response.status_code == 200

            body = json.loads(response.body)
            assert body["model_source"] == "mlflow"
            assert body["anomaly"] is False
            assert body["model_version"] == "Production"
            mock_model.predict.assert_called_once_with([[100.0]])

    @pytest.mark.asyncio
    async def test_predict_anomaly_detected(self, detector):
        """Testa quando anomalia é detectada"""
        request = Mock()
        request.url.path = "/predict/series_001"
        request.method = "POST"
        request.json = AsyncMock(
            return_value={"timestamp": "2024-01-01T00:00:00Z", "value": 100.0}
        )
        request.query_params = QueryParams()

        mock_model = Mock()
        mock_model.predict = Mock(return_value=[True])

        with patch.object(detector, "load_model") as mock_load:
            mock_load.return_value = (mock_model, "mlflow")

            response = await detector(request)
            assert response.status_code == 200

            body = json.loads(response.body)
            assert body["anomaly"] is True

    @pytest.mark.asyncio
    async def test_predict_with_custom_version(self, detector):
        """Testa predição com versão customizada"""
        request = Mock()
        request.url.path = "/predict/series_001"
        request.method = "POST"
        request.json = AsyncMock(
            return_value={"timestamp": "2024-01-01T00:00:00Z", "value": 100.0}
        )
        request.query_params = QueryParams({"version": "v2.0"})

        mock_model = Mock()
        mock_model.predict = Mock(return_value=[False])

        with patch.object(detector, "load_model") as mock_load:
            mock_load.return_value = (mock_model, "mlflow")

            response = await detector(request)
            assert response.status_code == 200

            mock_load.assert_called_once_with("series_001", "v2.0")

    @pytest.mark.asyncio
    async def test_predict_with_zero_value(self, detector):
        """Testa predição com valor zero"""
        request = Mock()
        request.url.path = "/predict/series_001"
        request.method = "POST"
        request.json = AsyncMock(
            return_value={"timestamp": "2024-01-01T00:00:00Z", "value": 0.0}
        )
        request.query_params = QueryParams()

        with patch.object(detector, "load_model") as mock_load:
            mock_load.return_value = (detector.fallback, "fallback")

            response = await detector(request)
            assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_predict_with_negative_value(self, detector):
        """Testa predição com valor negativo"""
        request = Mock()
        request.url.path = "/predict/series_001"
        request.method = "POST"
        request.json = AsyncMock(
            return_value={"timestamp": "2024-01-01T00:00:00Z", "value": -100.0}
        )
        request.query_params = QueryParams()

        with patch.object(detector, "load_model") as mock_load:
            mock_load.return_value = (detector.fallback, "fallback")

            response = await detector(request)
            assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_predict_with_very_large_value(self, detector):
        """Testa predição com valor extremamente grande"""
        request = Mock()
        request.url.path = "/predict/series_001"
        request.method = "POST"
        request.json = AsyncMock(
            return_value={"timestamp": "2024-01-01T00:00:00Z", "value": 1e10}
        )
        request.query_params = QueryParams()

        with patch.object(detector, "load_model") as mock_load:
            mock_load.return_value = (detector.fallback, "fallback")

            response = await detector(request)
            assert response.status_code == 200

    def test_load_model_not_found_mlflow_exception(self, detector):
        """Testa carregamento quando modelo não existe (MLflow exception)"""
        with patch("src.production.mlflow.pyfunc.load_model") as mock_load:
            mock_load.side_effect = mlflow.exceptions.MlflowException("Model not found")

            model, source = detector.load_model("nonexistent_series")

            assert source == "fallback"
            assert model == detector.fallback

    def test_load_model_not_found_general_exception(self, detector):
        """Testa carregamento quando há exceção geral"""
        with patch("src.production.mlflow.pyfunc.load_model") as mock_load:
            mock_load.side_effect = Exception("Network error")

            model, source = detector.load_model("nonexistent_series")

            assert source == "fallback"
            assert model == detector.fallback

    def test_load_model_success(self, detector):
        """Testa carregamento bem-sucedido do modelo"""
        mock_model = Mock()

        with patch("src.production.mlflow.pyfunc.load_model") as mock_load:
            mock_load.return_value = mock_model

            model, source = detector.load_model("series_001", "Production")

            assert source == "mlflow"
            assert model == mock_model
            mock_load.assert_called_once_with("models:/model_od_series_001/Production")

    def test_load_model_with_default_version(self, detector):
        """Testa carregamento com versão padrão"""
        mock_model = Mock()

        with patch("src.production.mlflow.pyfunc.load_model") as mock_load:
            mock_load.return_value = mock_model

            model, source = detector.load_model("series_001")

            assert source == "mlflow"
            mock_load.assert_called_once()
            call_args = mock_load.call_args[0][0]
            assert "series_001" in call_args
