"""
Tests para CircuitBreaker
"""

import asyncio
import sys
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

# Adiciona src ao path para import direto sem passar pelo __init__
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from src.circuit_breaker import CircuitBreaker, CircuitState


class TestCircuitBreakerInitialization:
    """Testes de inicialização"""

    def test_default_initialization(self):
        """Testa valores padrão"""
        cb = CircuitBreaker()
        assert cb.name == "mlflow"
        assert cb.retry_interval == 30.0
        assert cb.startup_retries == 5
        assert cb.startup_delay == 2.0
        assert cb.failure_threshold == 3
        assert cb.state == CircuitState.OPEN  # Começa OPEN

    def test_custom_initialization(self):
        """Testa valores customizados"""
        cb = CircuitBreaker(
            name="custom",
            retry_interval=60.0,
            startup_retries=10,
            startup_delay=1.0,
            failure_threshold=5,
        )
        assert cb.name == "custom"
        assert cb.retry_interval == 60.0
        assert cb.startup_retries == 10
        assert cb.startup_delay == 1.0
        assert cb.failure_threshold == 5


class TestCircuitBreakerStartup:
    """Testes de startup com retry"""

    def test_startup_success_first_attempt(self):
        """Testa conexão bem-sucedida na primeira tentativa"""
        cb = CircuitBreaker(startup_retries=3, startup_delay=0.01)
        health_check = Mock(return_value=True)

        result = cb.startup_with_retry(health_check)

        assert result is True
        assert cb.state == CircuitState.CLOSED
        assert health_check.call_count == 1

    def test_startup_success_after_retries(self):
        """Testa conexão bem-sucedida após algumas falhas"""
        cb = CircuitBreaker(startup_retries=5, startup_delay=0.01)
        # Falha 2 vezes, sucesso na terceira
        health_check = Mock(side_effect=[False, False, True])

        result = cb.startup_with_retry(health_check)

        assert result is True
        assert cb.state == CircuitState.CLOSED
        assert health_check.call_count == 3

    def test_startup_failure_all_attempts(self):
        """Testa falha em todas tentativas"""
        cb = CircuitBreaker(startup_retries=3, startup_delay=0.01)
        health_check = Mock(return_value=False)

        result = cb.startup_with_retry(health_check)

        assert result is False
        assert cb.state == CircuitState.OPEN
        assert health_check.call_count == 3

    def test_startup_with_exception(self):
        """Testa startup com exceções"""
        cb = CircuitBreaker(startup_retries=3, startup_delay=0.01)
        health_check = Mock(side_effect=[Exception("Network error"), False, True])

        result = cb.startup_with_retry(health_check)

        assert result is True
        assert cb.state == CircuitState.CLOSED
        assert health_check.call_count == 3

    def test_startup_stores_health_check(self):
        """Testa que health_check é armazenado para recovery"""
        cb = CircuitBreaker(startup_retries=1, startup_delay=0.01)
        health_check = Mock(return_value=True)

        cb.startup_with_retry(health_check)

        assert cb._health_check_fn == health_check


class TestCircuitBreakerStateTransitions:
    """Testes de transição de estados"""

    def test_record_success_in_closed(self):
        """Sucesso em CLOSED mantém CLOSED"""
        cb = CircuitBreaker()
        cb._state = CircuitState.CLOSED
        cb._failure_count = 2

        cb.record_success()

        assert cb.state == CircuitState.CLOSED
        assert cb._failure_count == 0

    def test_record_success_in_half_open(self):
        """Sucesso em HALF_OPEN transiciona para CLOSED"""
        cb = CircuitBreaker()
        cb._state = CircuitState.HALF_OPEN

        cb.record_success()

        assert cb.state == CircuitState.CLOSED
        assert cb._failure_count == 0

    def test_record_failure_below_threshold(self):
        """Falhas abaixo do threshold mantém CLOSED"""
        cb = CircuitBreaker(failure_threshold=3)
        cb._state = CircuitState.CLOSED

        cb.record_failure()
        assert cb.state == CircuitState.CLOSED
        assert cb._failure_count == 1

        cb.record_failure()
        assert cb.state == CircuitState.CLOSED
        assert cb._failure_count == 2

    def test_record_failure_at_threshold(self):
        """Falhas no threshold transiciona para OPEN"""
        cb = CircuitBreaker(failure_threshold=3)
        cb._state = CircuitState.CLOSED

        cb.record_failure()
        cb.record_failure()
        cb.record_failure()

        assert cb.state == CircuitState.OPEN
        assert cb._failure_count == 3

    def test_record_failure_in_half_open(self):
        """Falha em HALF_OPEN volta para OPEN"""
        cb = CircuitBreaker()
        cb._state = CircuitState.HALF_OPEN

        cb.record_failure()

        assert cb.state == CircuitState.OPEN

    def test_success_resets_failure_count(self):
        """Sucesso reseta contador de falhas"""
        cb = CircuitBreaker(failure_threshold=3)
        cb._state = CircuitState.CLOSED

        cb.record_failure()
        cb.record_failure()
        assert cb._failure_count == 2

        cb.record_success()
        assert cb._failure_count == 0

        # Precisa de 3 novas falhas para abrir
        cb.record_failure()
        cb.record_failure()
        assert cb.state == CircuitState.CLOSED


class TestCircuitBreakerShouldAttempt:
    """Testes do método should_attempt"""

    def test_should_attempt_when_closed(self):
        """CLOSED sempre permite tentativas"""
        cb = CircuitBreaker()
        cb._state = CircuitState.CLOSED

        assert cb.should_attempt() is True

    def test_should_attempt_when_open_before_interval(self):
        """OPEN não permite antes do retry_interval"""
        cb = CircuitBreaker(retry_interval=10.0)
        cb._state = CircuitState.OPEN
        cb._last_failure_time = time.time()

        assert cb.should_attempt() is False

    def test_should_attempt_when_open_after_interval(self):
        """OPEN permite após retry_interval e vai para HALF_OPEN"""
        cb = CircuitBreaker(retry_interval=0.01)
        cb._state = CircuitState.OPEN
        cb._last_failure_time = time.time() - 1  # 1 segundo atrás

        assert cb.should_attempt() is True
        assert cb.state == CircuitState.HALF_OPEN

    def test_should_attempt_when_half_open(self):
        """HALF_OPEN permite uma tentativa"""
        cb = CircuitBreaker()
        cb._state = CircuitState.HALF_OPEN

        assert cb.should_attempt() is True


class TestCircuitBreakerStatus:
    """Testes do método get_status"""

    def test_get_status_structure(self):
        """Testa estrutura do status"""
        cb = CircuitBreaker(name="test", retry_interval=30.0)
        cb._state = CircuitState.CLOSED
        cb._failure_count = 2

        status = cb.get_status()

        assert status["name"] == "test"
        assert status["state"] == "closed"
        assert status["is_available"] is True
        assert status["failure_count"] == 2
        assert status["retry_interval"] == 30.0
        assert "last_failure_time" in status
        assert "last_success_time" in status

    def test_is_available_property(self):
        """Testa propriedade is_available"""
        cb = CircuitBreaker()

        cb._state = CircuitState.CLOSED
        assert cb.is_available is True

        cb._state = CircuitState.OPEN
        assert cb.is_available is False

        cb._state = CircuitState.HALF_OPEN
        assert cb.is_available is False


class TestCircuitBreakerBackgroundRecovery:
    """Testes do recovery em background"""

    @pytest.mark.asyncio
    async def test_start_background_recovery(self):
        """Testa início do background recovery"""
        cb = CircuitBreaker()

        await cb.start_background_recovery()

        assert cb._recovery_task is not None
        assert not cb._recovery_task.done()

        await cb.stop_background_recovery()
        assert cb._recovery_task is None

    @pytest.mark.asyncio
    async def test_background_recovery_recovers_service(self):
        """Testa que background recovery reconecta serviço"""
        cb = CircuitBreaker(retry_interval=0.05)  # 50ms
        cb._state = CircuitState.OPEN

        # Health check retorna True
        health_check = Mock(return_value=True)
        cb._health_check_fn = health_check

        await cb.start_background_recovery()

        # Espera recovery acontecer
        await asyncio.sleep(0.1)

        assert cb.state == CircuitState.CLOSED
        assert health_check.called

        await cb.stop_background_recovery()

    @pytest.mark.asyncio
    async def test_background_recovery_ignores_closed_state(self):
        """Background recovery não faz nada se já CLOSED"""
        cb = CircuitBreaker(retry_interval=0.05)
        cb._state = CircuitState.CLOSED

        health_check = Mock(return_value=True)
        cb._health_check_fn = health_check

        await cb.start_background_recovery()
        await asyncio.sleep(0.1)

        # Não deve chamar health check se já está CLOSED
        assert not health_check.called

        await cb.stop_background_recovery()

    @pytest.mark.asyncio
    async def test_stop_cancels_task(self):
        """Testa que stop cancela a task"""
        cb = CircuitBreaker(retry_interval=60.0)

        await cb.start_background_recovery()
        task = cb._recovery_task

        await cb.stop_background_recovery()

        assert task.cancelled() or task.done()
        assert cb._recovery_task is None


class TestCircuitBreakerThreadSafety:
    """Testes básicos de thread safety"""

    def test_concurrent_record_operations(self):
        """Testa operações concorrentes"""
        import threading

        cb = CircuitBreaker(failure_threshold=100)
        cb._state = CircuitState.CLOSED

        def record_failures():
            for _ in range(50):
                cb.record_failure()

        def record_successes():
            for _ in range(50):
                cb.record_success()

        threads = [
            threading.Thread(target=record_failures),
            threading.Thread(target=record_successes),
        ]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Não deve ter exceções, estado deve ser consistente
        assert cb.state in [CircuitState.CLOSED, CircuitState.OPEN]


class TestCircuitBreakerRepr:
    """Testes de representação"""

    def test_repr(self):
        """Testa __repr__"""
        cb = CircuitBreaker(name="test")
        cb._state = CircuitState.HALF_OPEN

        assert repr(cb) == "CircuitBreaker(test, state=half_open)"
