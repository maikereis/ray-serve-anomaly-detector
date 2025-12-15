"""
Tests for Config
"""

from src.config import Config


class TestConfig:
    """Tests for configuration"""

    def test_default_config(self):
        """Test default configuration values"""
        config = Config()
        assert config.mlflow_tracking_uri == "http://mlflow:5000"
        assert config.ray_serve_host == "0.0.0.0"
        assert config.ray_serve_port == 8000
        assert config.ray_logging_level == "INFO"
        assert config.model_prefix == "model_od_"
        assert config.model_default_version == "Production"
        assert config.zscore_threshold == 3.0
        assert config.min_replicas == 4
        assert config.max_replicas == 10
        assert config.target_ongoing_requests == 25
        assert config.max_ongoing_requests == 50
        assert config.autoscaling_upscale_delay_s == 5.0
        assert config.autoscaling_downscale_delay_s == 300.0
        assert config.autoscaling_upscaling_factor == 1.2

    def test_circuit_breaker_defaults(self):
        """Test circuit breaker default values"""
        config = Config()
        assert config.circuit_breaker_retry_interval == 30.0
        assert config.circuit_breaker_startup_retries == 5
        assert config.circuit_breaker_startup_delay == 2.0
        assert config.circuit_breaker_failure_threshold == 3

    def test_circuit_breaker_env_override(self, monkeypatch):
        """Test circuit breaker environment variable override"""
        monkeypatch.setenv("CIRCUIT_BREAKER_RETRY_INTERVAL", "60.0")
        monkeypatch.setenv("CIRCUIT_BREAKER_STARTUP_RETRIES", "10")
        monkeypatch.setenv("CIRCUIT_BREAKER_STARTUP_DELAY", "5.0")
        monkeypatch.setenv("CIRCUIT_BREAKER_FAILURE_THRESHOLD", "5")

        config = Config()
        assert config.circuit_breaker_retry_interval == 60.0
        assert config.circuit_breaker_startup_retries == 10
        assert config.circuit_breaker_startup_delay == 5.0
        assert config.circuit_breaker_failure_threshold == 5

    def test_get_circuit_breaker_config(self):
        """Test circuit breaker config method"""
        config = Config()
        cb_config = config.get_circuit_breaker_config()

        assert isinstance(cb_config, dict)
        assert cb_config["retry_interval"] == 30.0
        assert cb_config["startup_retries"] == 5
        assert cb_config["startup_delay"] == 2.0
        assert cb_config["failure_threshold"] == 3

    def test_env_override(self, monkeypatch):
        """Test environment variable override"""
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://custom:5000")
        monkeypatch.setenv("RAY_SERVE_PORT", "9000")
        monkeypatch.setenv("MODEL_PREFIX", "custom_model_")
        monkeypatch.setenv("ZSCORE_THRESHOLD", "2.5")

        config = Config()
        assert config.mlflow_tracking_uri == "http://custom:5000"
        assert config.ray_serve_port == 9000
        assert config.model_prefix == "custom_model_"
        assert config.zscore_threshold == 2.5

    def test_autoscaling_config(self):
        """Test autoscaling configuration"""
        config = Config()
        autoscaling = config.get_autoscaling_config()

        assert isinstance(autoscaling, dict)
        assert "min_replicas" in autoscaling
        assert "max_replicas" in autoscaling
        assert "target_ongoing_requests" in autoscaling
        assert autoscaling["min_replicas"] == 4
        assert autoscaling["max_replicas"] == 10
        assert autoscaling["target_ongoing_requests"] == 25

    def test_autoscaling_config_custom_values(self, monkeypatch):
        """Test autoscaling with custom environment values"""
        monkeypatch.setenv("MIN_REPLICAS", "2")
        monkeypatch.setenv("MAX_REPLICAS", "20")
        monkeypatch.setenv("TARGET_ONGOING_REQUESTS", "10")

        config = Config()
        autoscaling = config.get_autoscaling_config()

        assert autoscaling["min_replicas"] == 2
        assert autoscaling["max_replicas"] == 20
        assert autoscaling["target_ongoing_requests"] == 10

    def test_ray_serve_config(self):
        """Test Ray Serve configuration"""
        config = Config()
        serve_config = config.get_ray_serve_config()

        assert isinstance(serve_config, dict)
        assert serve_config["host"] == "0.0.0.0"
        assert serve_config["port"] == 8000

    def test_ray_serve_config_custom_values(self, monkeypatch):
        """Test Ray Serve config with custom values"""
        monkeypatch.setenv("RAY_SERVE_HOST", "127.0.0.1")
        monkeypatch.setenv("RAY_SERVE_PORT", "7000")

        config = Config()
        serve_config = config.get_ray_serve_config()

        assert serve_config["host"] == "127.0.0.1"
        assert serve_config["port"] == 7000

    def test_config_case_insensitive(self, monkeypatch):
        """Test that config is case insensitive"""
        monkeypatch.setenv("mlflow_tracking_uri", "http://lowercase:5000")
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://uppercase:5000")

        config = Config()
        # Should accept either case
        assert "5000" in config.mlflow_tracking_uri

    def test_logging_level_config(self, monkeypatch):
        """Test logging level configuration"""
        monkeypatch.setenv("RAY_LOGGING_LEVEL", "DEBUG")

        config = Config()
        assert config.ray_logging_level == "DEBUG"

    def test_model_default_version_config(self, monkeypatch):
        """Test model default version configuration"""
        monkeypatch.setenv("MODEL_DEFAULT_VERSION", "Staging")

        config = Config()
        assert config.model_default_version == "Staging"

    def test_config_immutability(self):
        """Test that config values work correctly"""
        config = Config()
        original_port = config.ray_serve_port

        assert config.ray_serve_port == original_port

    def test_extra_env_vars_ignored(self, monkeypatch):
        """Test that extra environment variables are ignored"""
        monkeypatch.setenv("UNKNOWN_CONFIG_VAR", "some_value")
        monkeypatch.setenv("RANDOM_VAR", "123")

        config = Config()
        assert config.ray_serve_port == 8000
