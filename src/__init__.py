"""
Ray Serve Anomaly Detection System
"""

from .config import Config, config
from .fallback import ZScoreFallback
from .production import AnomalyDetector, AnomalyDetectorLogic

__version__ = "1.0.0"

__all__ = [
    "Config",
    "config",
    "ZScoreFallback",
    "AnomalyDetector",
    "AnomalyDetectorLogic",
]
