"""
Configuração global de testes
"""

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# Mock MLflow antes de qualquer import
@pytest.fixture(scope="session", autouse=True)
def mock_mlflow_global():
    """Mock global do MLflow para evitar criação de mlruns/"""
    with (
        patch("mlflow.set_tracking_uri"),
        patch("mlflow.MlflowClient"),
        patch("mlflow.pyfunc.load_model"),
    ):
        yield


@pytest.fixture(autouse=True)
def setup_test_env(tmp_path, monkeypatch):
    """Configura ambiente de teste isolado"""
    # Don't override MLFLOW_TRACKING_URI or RAY_LOGGING_LEVEL
    # to allow default config values to be tested

    original_cwd = Path.cwd()
    os.chdir(tmp_path)

    yield

    os.chdir(original_cwd)


@pytest.fixture
def mock_mlflow_client():
    """Mock do MLflow client para testes"""
    mock_client = MagicMock()
    return mock_client
