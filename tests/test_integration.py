"""
Integration tests for complete workflow
"""

import json
from unittest.mock import AsyncMock, Mock, patch

import pytest
import pytest_asyncio

from src.production import AsyncAnomalyDetectorLogic


class TestIntegration:
    """End-to-end integration tests"""

    @pytest_asyncio.fixture
    async def detector(self):
        det = AsyncAnomalyDetectorLogic()
        await det.async_init()
        yield det
        await det.stop_background_tasks()

    @pytest.mark.asyncio
    async def test_full_prediction_workflow_mlflow(self, detector):
        """Test complete workflow with MLflow model"""
        # Setup
        mock_model = Mock()
        mock_model.predict = Mock(return_value=[True])

        with patch.object(detector, "load_model", new_callable=AsyncMock) as mock_load:
            mock_load.return_value = (mock_model, "mlflow")

            # Single prediction
            request = Mock()
            request.url.path = "/predict/series_001"
            request.method = "POST"
            request.json = AsyncMock(
                return_value={"timestamp": "2024-01-01T00:00:00Z", "value": 100.0}
            )
            request.query_params = {"version": "Production"}

            response = await detector(request)
            body = json.loads(response.body)

            assert response.status_code == 200
            assert body["anomaly"] is True
            assert body["series_id"] == "series_001"
            assert body["model_version"] == "Production"
            assert body["model_source"] == "mlflow"
            assert body["timestamp"] == "2024-01-01T00:00:00Z"
            assert body["value"] == 100.0
            assert "processed_at" in body

    @pytest.mark.asyncio
    async def test_full_prediction_workflow_fallback(self, detector):
        """Test complete workflow with fallback"""
        with patch.object(detector, "load_model", new_callable=AsyncMock) as mock_load:
            mock_load.return_value = (detector.fallback, "fallback")

            detector.fallback.update_stats({"mean": 100.0, "std": 10.0})

            request = Mock()
            request.url.path = "/predict/series_999"
            request.method = "POST"
            request.json = AsyncMock(
                return_value={
                    "timestamp": "2024-01-01T00:00:00Z",
                    "value": 200.0,
                }
            )
            request.query_params = {}

            response = await detector(request)
            body = json.loads(response.body)

            assert response.status_code == 200
            assert body["anomaly"] is True
            assert body["model_source"] == "fallback"
            assert body["model_version"] == "fallback"

    @pytest.mark.asyncio
    async def test_model_loading_fallback_chain(self, detector):
        """Test that MLflow failure correctly falls back"""
        # Patch the actual MLflow load function at the module level
        with patch("mlflow.pyfunc.load_model") as mock_mlflow_load:
            mock_mlflow_load.side_effect = Exception("MLflow unavailable")

            # Call load_model (it's async, so use await)
            model, source = await detector.load_model("series_001", "Production")

            assert source == "fallback"
            assert model == detector.fallback

            # Now test that predictions work with fallback
            request = Mock()
            request.url.path = "/predict/series_001"
            request.method = "POST"
            request.json = AsyncMock(
                return_value={"timestamp": "2024-01-01T00:00:00Z", "value": 100.0}
            )
            request.query_params = {}

            response = await detector(request)
            assert response.status_code == 200
            
            body = json.loads(response.body)
            assert body["model_source"] == "fallback"