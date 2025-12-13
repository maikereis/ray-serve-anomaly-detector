"""
Tests para HTTP method validation
"""

import json
from unittest.mock import AsyncMock, Mock, patch

import pytest
import pytest_asyncio
from starlette.datastructures import QueryParams

from src.production import AsyncAnomalyDetectorLogic


class TestHTTPMethodValidation:
    """Testes de validação de métodos HTTP"""

    @pytest_asyncio.fixture
    async def detector(self):
        det = AsyncAnomalyDetectorLogic()
        await det.async_init()
        yield det
        await det.stop_background_tasks()

    @pytest.mark.asyncio
    async def test_health_check_get_success(self, detector):
        """Health check deve aceitar GET"""
        request = Mock()
        request.url.path = "/-/healthz"
        request.method = "GET"

        response = await detector(request)
        assert response.status_code == 200
        body = json.loads(response.body)
        assert body["status"] == "healthy"

    @pytest.mark.asyncio
    async def test_health_check_post_rejected(self, detector):
        """Health check deve rejeitar POST"""
        request = Mock()
        request.url.path = "/-/healthz"
        request.method = "POST"

        response = await detector(request)
        assert response.status_code == 405
        body = json.loads(response.body)
        assert "Method not allowed" in body["error"]

    @pytest.mark.asyncio
    async def test_root_get_returns_documentation(self, detector):
        """Root path com GET deve retornar documentação da API"""
        request = Mock()
        request.url.path = "/"
        request.method = "GET"

        response = await detector(request)
        assert response.status_code == 200
        body = json.loads(response.body)
        assert body["service"] == "Async Ray Serve Anomaly Detector"
        assert "endpoints" in body
        assert body["status"] == "ready"

    @pytest.mark.asyncio
    async def test_root_post_rejected(self, detector):
        """Root path com POST deve ser rejeitado"""
        request = Mock()
        request.url.path = "/"
        request.method = "POST"

        response = await detector(request)
        assert response.status_code == 405

    @pytest.mark.asyncio
    async def test_predict_get_rejected(self, detector):
        """Predição com GET deve ser rejeitada"""
        request = Mock()
        request.url.path = "/predict/series_001"
        request.method = "GET"

        response = await detector(request)
        assert response.status_code == 405
        body = json.loads(response.body)
        assert "Method not allowed" in body["error"]
        assert "POST" in body["hint"]

    @pytest.mark.asyncio
    async def test_predict_post_success(self, detector):
        """Predição com POST deve funcionar"""
        request = Mock()
        request.url.path = "/predict/series_001"
        request.method = "POST"
        request.json = AsyncMock(
            return_value={"timestamp": "2024-01-01T00:00:00Z", "value": 100.0}
        )
        request.query_params = QueryParams()

        with patch.object(detector, "load_model", new_callable=AsyncMock) as mock_load:
            mock_load.return_value = (detector.fallback, "fallback")
            response = await detector(request)
            assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_batch_get_rejected(self, detector):
        """Batch com GET deve ser rejeitado"""
        request = Mock()
        request.url.path = "/predict/series_001/batch"
        request.method = "GET"

        response = await detector(request)
        assert response.status_code == 405

    @pytest.mark.asyncio
    async def test_batch_post_success(self, detector):
        """Batch com POST deve funcionar"""
        request = Mock()
        request.url.path = "/predict/series_001/batch"
        request.method = "POST"
        request.json = AsyncMock(
            return_value={
                "data": [{"timestamp": "2024-01-01T00:00:00Z", "value": 100.0}]
            }
        )
        request.query_params = QueryParams()

        with patch.object(detector, "load_model", new_callable=AsyncMock) as mock_load:
            mock_load.return_value = (detector.fallback, "fallback")
            response = await detector(request)
            assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_predict_put_rejected(self, detector):
        """Predição com PUT deve ser rejeitada"""
        request = Mock()
        request.url.path = "/predict/series_001"
        request.method = "PUT"

        response = await detector(request)
        assert response.status_code == 405

    @pytest.mark.asyncio
    async def test_predict_delete_rejected(self, detector):
        """Predição com DELETE deve ser rejeitada"""
        request = Mock()
        request.url.path = "/predict/series_001"
        request.method = "DELETE"

        response = await detector(request)
        assert response.status_code == 405

    @pytest.mark.asyncio
    async def test_predict_patch_rejected(self, detector):
        """Predição com PATCH deve ser rejeitada"""
        request = Mock()
        request.url.path = "/predict/series_001"
        request.method = "PATCH"

        response = await detector(request)
        assert response.status_code == 405
