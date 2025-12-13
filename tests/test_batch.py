"""
Tests para Batch Prediction Endpoint (ASYNC VERSION)
"""

import json
from unittest.mock import AsyncMock, Mock, patch

import pytest
import pytest_asyncio
from starlette.datastructures import QueryParams

from src.production import AsyncAnomalyDetectorLogic


class TestBatchPrediction:
    """Testes do endpoint batch"""

    @pytest_asyncio.fixture
    async def detector(self):
        """Fixture do detector async"""
        det = AsyncAnomalyDetectorLogic()
        await det.async_init()
        yield det
        await det.stop_background_tasks()

    @pytest.mark.asyncio
    async def test_batch_missing_series_id(self, detector):
        """Testa batch sem series_id no path"""
        request = Mock()
        request.url.path = "/predict/batch"
        request.method = "POST"
        request.json = AsyncMock(return_value={"data": []})
        request.query_params = QueryParams()

        response = await detector(request)
        assert response.status_code == 400

        body = json.loads(response.body)
        assert "series_id" in body["error"]

    @pytest.mark.asyncio
    async def test_batch_missing_data_field(self, detector):
        """Testa batch sem campo data"""
        request = Mock()
        request.url.path = "/predict/series_001/batch"
        request.method = "POST"
        request.json = AsyncMock(return_value={})
        request.query_params = QueryParams()

        response = await detector(request)
        assert response.status_code == 400

        body = json.loads(response.body)
        assert "Missing or invalid 'data' field" in body["error"]

    @pytest.mark.asyncio
    async def test_batch_empty_data_field(self, detector):
        """Testa batch com campo data vazio"""
        request = Mock()
        request.url.path = "/predict/series_001/batch"
        request.method = "POST"
        request.json = AsyncMock(return_value={"data": []})
        request.query_params = QueryParams()

        response = await detector(request)
        assert response.status_code == 400

        body = json.loads(response.body)
        assert "Missing or invalid 'data' field" in body["error"]

    @pytest.mark.asyncio
    async def test_batch_malformed_json(self, detector):
        """Testa batch com JSON malformado"""
        request = Mock()
        request.url.path = "/predict/series_001/batch"
        request.method = "POST"
        request.json = AsyncMock(side_effect=ValueError("Invalid JSON"))
        request.query_params = QueryParams()

        response = await detector(request)
        assert response.status_code == 400

        body = json.loads(response.body)
        assert "Invalid JSON" in body["error"]

    @pytest.mark.asyncio
    async def test_batch_prediction_success(self, detector):
        """Testa predição batch bem-sucedida"""
        request = Mock()
        request.url.path = "/predict/series_001/batch"
        request.method = "POST"
        request.json = AsyncMock(
            return_value={
                "data": [
                    {"timestamp": "2024-01-01T00:00:00Z", "value": 100.0},
                    {"timestamp": "2024-01-01T01:00:00Z", "value": 200.0},
                    {"timestamp": "2024-01-01T02:00:00Z", "value": 150.0},
                ]
            }
        )
        request.query_params = QueryParams()

        mock_model = Mock()
        mock_model.predict = Mock(return_value=[[False], [True], [False]])

        with patch.object(detector, "load_model", new_callable=AsyncMock) as mock_load:
            mock_load.return_value = (mock_model, "mlflow")

            response = await detector(request)
            assert response.status_code == 200

            body = json.loads(response.body)
            assert body["series_id"] == "series_001"
            assert body["total_points"] == 3
            assert body["total_anomalies"] == 1
            assert len(body["results"]) == 3

            # Check predictions
            assert body["results"][0]["anomaly"] is False
            assert body["results"][1]["anomaly"] is True
            assert body["results"][2]["anomaly"] is False

            mock_model.predict.assert_called_once_with([[100.0], [200.0], [150.0]])

    @pytest.mark.asyncio
    async def test_batch_with_fallback(self, detector):
        """Testa batch usando fallback detector"""
        request = Mock()
        request.url.path = "/predict/series_999/batch"
        request.method = "POST"
        request.json = AsyncMock(
            return_value={
                "data": [
                    {"timestamp": "2024-01-01T00:00:00Z", "value": 100.0},
                    {"timestamp": "2024-01-01T01:00:00Z", "value": 200.0},
                ]
            }
        )
        request.query_params = QueryParams()

        with patch.object(detector, "load_model", new_callable=AsyncMock) as mock_load:
            mock_load.return_value = (detector.fallback, "fallback")

            response = await detector(request)
            assert response.status_code == 200

            body = json.loads(response.body)
            assert body["model_source"] == "fallback"
            assert body["model_version"] == "fallback"
            assert body["total_points"] == 2
            assert len(body["results"]) == 2

            assert "anomaly" in body["results"][0]
            assert "anomaly" in body["results"][1]

    @pytest.mark.asyncio
    async def test_batch_with_invalid_points(self, detector):
        """Testa batch com pontos inválidos"""
        request = Mock()
        request.url.path = "/predict/series_001/batch"
        request.method = "POST"
        request.json = AsyncMock(
            return_value={
                "data": [
                    {"timestamp": "2024-01-01T00:00:00Z", "value": 100.0},
                    {"timestamp": "2024-01-01T01:00:00Z"},
                    {"value": 150.0},
                ]
            }
        )
        request.query_params = QueryParams()

        with patch.object(detector, "load_model", new_callable=AsyncMock) as mock_load:
            mock_load.return_value = (detector.fallback, "fallback")

            response = await detector(request)
            assert response.status_code == 200

            body = json.loads(response.body)
            assert len(body["results"]) == 3

            assert "anomaly" in body["results"][0]
            assert body["results"][0]["anomaly"] in [True, False]

            assert "error" in body["results"][1]
            assert "error" in body["results"][2]

    @pytest.mark.asyncio
    async def test_batch_mixed_valid_invalid(self, detector):
        """Testa batch com mix de pontos válidos e inválidos."""
        request = Mock()
        request.url.path = "/predict/series_001/batch"
        request.method = "POST"
        request.json = AsyncMock(
            return_value={
                "data": [
                    {"timestamp": "2024-01-01T00:00:00Z", "value": 100.0},
                    {"timestamp": "2024-01-01T01:00:00Z"},
                    {"timestamp": "2024-01-01T02:00:00Z", "value": 150.0},
                    {"value": 200.0},
                    {"timestamp": "2024-01-01T04:00:00Z", "value": 175.0},
                ]
            }
        )
        request.query_params = QueryParams()

        mock_model = Mock()
        mock_model.predict = Mock(return_value=[[False], [True], [False]])

        with patch.object(detector, "load_model", new_callable=AsyncMock) as mock_load:
            mock_load.return_value = (mock_model, "mlflow")

            response = await detector(request)
            assert response.status_code == 200

            body = json.loads(response.body)
            assert body["total_points"] == 5
            assert body["total_anomalies"] == 1
            assert len(body["results"]) == 5

            assert "anomaly" in body["results"][0]
            assert body["results"][0]["anomaly"] is False

            assert "anomaly" in body["results"][2]
            assert body["results"][2]["anomaly"] is True

            assert "anomaly" in body["results"][4]
            assert body["results"][4]["anomaly"] is False

            assert "error" in body["results"][1]
            assert "error" in body["results"][3]

            mock_model.predict.assert_called_once_with([[100.0], [150.0], [175.0]])

    @pytest.mark.asyncio
    async def test_batch_with_custom_version(self, detector):
        """Testa batch com versão customizada"""
        request = Mock()
        request.url.path = "/predict/series_001/batch"
        request.method = "POST"
        request.json = AsyncMock(
            return_value={
                "data": [{"timestamp": "2024-01-01T00:00:00Z", "value": 100.0}]
            }
        )
        request.query_params = QueryParams({"version": "Staging"})

        mock_model = Mock()
        mock_model.predict = Mock(return_value=[[False]])

        with patch.object(detector, "load_model", new_callable=AsyncMock) as mock_load:
            mock_load.return_value = (mock_model, "mlflow")

            response = await detector(request)
            assert response.status_code == 200

            body = json.loads(response.body)
            assert body["model_version"] == "Staging"
            mock_load.assert_called_once_with("series_001", "Staging")

            mock_model.predict.assert_called_once_with([[100.0]])

    @pytest.mark.asyncio
    async def test_batch_response_structure(self, detector):
        """Testa estrutura completa da resposta batch"""
        request = Mock()
        request.url.path = "/predict/series_001/batch"
        request.method = "POST"
        request.json = AsyncMock(
            return_value={
                "data": [
                    {"timestamp": "2024-01-01T00:00:00Z", "value": 100.0},
                    {"timestamp": "2024-01-01T01:00:00Z", "value": 150.0},
                ]
            }
        )
        request.query_params = QueryParams()

        with patch.object(detector, "load_model", new_callable=AsyncMock) as mock_load:
            mock_load.return_value = (detector.fallback, "fallback")

            response = await detector(request)
            assert response.status_code == 200

            body = json.loads(response.body)

            assert "series_id" in body
            assert "model_version" in body
            assert "model_source" in body
            assert "total_points" in body
            assert "total_anomalies" in body
            assert "total_latency_ms" in body
            assert "results" in body
            assert "processed_at" in body

            assert len(body["results"]) == 2
            for result in body["results"]:
                assert "timestamp" in result
                assert "value" in result
                assert "anomaly" in result
                assert isinstance(result["anomaly"], bool)

    @pytest.mark.asyncio
    async def test_batch_all_invalid_points(self, detector):
        """Testa batch onde todos os pontos são inválidos"""
        request = Mock()
        request.url.path = "/predict/series_001/batch"
        request.method = "POST"
        request.json = AsyncMock(
            return_value={
                "data": [
                    {"timestamp": "2024-01-01T00:00:00Z"},
                    {"value": 150.0},
                    {},
                ]
            }
        )
        request.query_params = QueryParams()

        mock_model = Mock()
        mock_model.predict = Mock(return_value=[])

        with patch.object(detector, "load_model", new_callable=AsyncMock) as mock_load:
            mock_load.return_value = (mock_model, "mlflow")

            response = await detector(request)
            assert response.status_code == 200

            body = json.loads(response.body)
            assert body["total_points"] == 3
            assert body["total_anomalies"] == 0
            assert len(body["results"]) == 3

            # All points should have errors
            for result in body["results"]:
                assert "error" in result
                assert "anomaly" not in result

            mock_model.predict.assert_not_called()

    @pytest.mark.asyncio
    async def test_batch_anomaly_counting(self, detector):
        """Testa contagem correta de anomalias"""
        request = Mock()
        request.url.path = "/predict/series_001/batch"
        request.method = "POST"
        request.json = AsyncMock(
            return_value={
                "data": [
                    {"timestamp": "2024-01-01T00:00:00Z", "value": 100.0},
                    {"timestamp": "2024-01-01T01:00:00Z", "value": 200.0},
                    {"timestamp": "2024-01-01T02:00:00Z", "value": 150.0},
                    {"timestamp": "2024-01-01T03:00:00Z", "value": 175.0},
                ]
            }
        )
        request.query_params = QueryParams()

        mock_model = Mock()
        # 2 anomalies out of 4 predictions
        mock_model.predict = Mock(return_value=[[True], [False], [True], [False]])

        with patch.object(detector, "load_model", new_callable=AsyncMock) as mock_load:
            mock_load.return_value = (mock_model, "mlflow")

            response = await detector(request)
            assert response.status_code == 200

            body = json.loads(response.body)
            assert body["total_points"] == 4
            assert body["total_anomalies"] == 2

            # Verify which ones are anomalies
            assert body["results"][0]["anomaly"] is True
            assert body["results"][1]["anomaly"] is False
            assert body["results"][2]["anomaly"] is True
            assert body["results"][3]["anomaly"] is False
