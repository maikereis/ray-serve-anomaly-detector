"""
Performance and load tests
"""

import asyncio
import json
from unittest.mock import AsyncMock, Mock, patch

import pytest
import pytest_asyncio

from src.production import AsyncAnomalyDetectorLogic


class TestPerformance:
    """Performance tests"""

    @pytest_asyncio.fixture
    async def detector(self):
        det = AsyncAnomalyDetectorLogic()
        await det.async_init()
        yield det
        await det.stop_background_tasks()

    @pytest.mark.asyncio
    async def test_concurrent_predictions(self, detector):
        """Test handling multiple concurrent requests"""
        mock_model = Mock()
        mock_model.predict = Mock(return_value=[False])

        with patch.object(detector, "load_model", new_callable=AsyncMock) as mock_load:
            mock_load.return_value = (mock_model, "mlflow")

            tasks = []
            for i in range(100):
                request = Mock()
                request.url.path = f"/predict/series_{i:03d}"
                request.method = "POST"
                request.json = AsyncMock(
                    return_value={
                        "timestamp": "2024-01-01T00:00:00Z",
                        "value": float(i),
                    }
                )
                request.query_params = {}
                tasks.append(detector(request))

            responses = await asyncio.gather(*tasks)
            assert all(r.status_code == 200 for r in responses)

    @pytest.mark.asyncio
    async def test_large_batch_prediction(self, detector):
        """Test batch prediction with large dataset"""
        large_data = [
            {"timestamp": f"2024-01-01T{i:02d}:00:00Z", "value": float(i)}
            for i in range(1000)
        ]

        request = Mock()
        request.url.path = "/predict/series_001/batch"
        request.method = "POST"
        request.json = AsyncMock(return_value={"data": large_data})
        request.query_params = {}

        with patch.object(detector, "load_model", new_callable=AsyncMock) as mock_load:
            mock_load.return_value = (detector.fallback, "fallback")

            response = await detector(request)
            body = json.loads(response.body)

            assert response.status_code == 200
            assert body["total_points"] == 1000
            assert len(body["results"]) == 1000
