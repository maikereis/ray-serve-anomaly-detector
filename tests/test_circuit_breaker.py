"""
Tests para AsyncCircuitBreaker
"""

import asyncio
import time

import pytest

from src.async_circuit_breaker import AsyncCircuitBreaker, CircuitState


class TestCircuitBreakerInitialization:
    """Testes de inicialização"""

    def test_default_initialization(self):
        """Testa valores padrão"""
        cb = AsyncCircuitBreaker()
        assert cb.name == "mlflow"
        assert cb.retry_interval == 30.0
        assert cb.startup_retries == 5
        assert cb.startup_delay == 2.0
        assert cb.failure_threshold == 3
        assert cb.state == CircuitState.OPEN

    def test_custom_initialization(self):
        """Testa valores customizados"""
        cb = AsyncCircuitBreaker(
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

    @pytest.mark.asyncio
    async def test_startup_success_first_attempt(self):
        """Testa conexão bem-sucedida na primeira tentativa"""
        cb = AsyncCircuitBreaker(startup_retries=3, startup_delay=0.01)

        async def health_check():
            return True

        result = await cb.startup_with_retry(health_check)

        assert result is True
        assert cb.state == CircuitState.CLOSED

    @pytest.mark.asyncio
    async def test_startup_success_after_retries(self):
        """Testa conexão bem-sucedida após algumas falhas"""
        cb = AsyncCircuitBreaker(startup_retries=5, startup_delay=0.01)

        attempts = [False, False, True]
        attempt_idx = 0

        async def health_check():
            nonlocal attempt_idx
            result = attempts[attempt_idx]
            attempt_idx += 1
            return result

        result = await cb.startup_with_retry(health_check)

        assert result is True
        assert cb.state == CircuitState.CLOSED

    @pytest.mark.asyncio
    async def test_startup_failure_all_attempts(self):
        """Testa falha em todas tentativas"""
        cb = AsyncCircuitBreaker(startup_retries=3, startup_delay=0.01)

        async def health_check():
            return False

        result = await cb.startup_with_retry(health_check)

        assert result is False
        assert cb.state == CircuitState.OPEN

    @pytest.mark.asyncio
    async def test_startup_with_exception(self):
        """Testa startup com exceções"""
        cb = AsyncCircuitBreaker(startup_retries=3, startup_delay=0.01)

        attempts = [Exception("Network error"), False, True]
        attempt_idx = 0

        async def health_check():
            nonlocal attempt_idx
            result = attempts[attempt_idx]
            attempt_idx += 1
            if isinstance(result, Exception):
                raise result
            return result

        result = await cb.startup_with_retry(health_check)

        assert result is True
        assert cb.state == CircuitState.CLOSED

    @pytest.mark.asyncio
    async def test_startup_stores_health_check(self):
        """Testa que health_check é armazenado para recovery"""
        cb = AsyncCircuitBreaker(startup_retries=1, startup_delay=0.01)

        async def health_check():
            return True

        await cb.startup_with_retry(health_check)

        assert cb._health_check_fn == health_check


class TestCircuitBreakerStateTransitions:
    """Testes de transição de estados"""

    @pytest.mark.asyncio
    async def test_record_success_in_closed(self):
        """Sucesso em CLOSED mantém CLOSED"""
        cb = AsyncCircuitBreaker()
        async with cb._lock:
            cb._state = CircuitState.CLOSED
            cb._failure_count = 2

        await cb.record_success()

        assert cb.state == CircuitState.CLOSED
        assert cb._failure_count == 0

    @pytest.mark.asyncio
    async def test_record_success_in_half_open(self):
        """Sucesso em HALF_OPEN transiciona para CLOSED"""
        cb = AsyncCircuitBreaker()
        async with cb._lock:
            cb._state = CircuitState.HALF_OPEN

        await cb.record_success()

        assert cb.state == CircuitState.CLOSED
        assert cb._failure_count == 0

    @pytest.mark.asyncio
    async def test_record_failure_below_threshold(self):
        """Falhas abaixo do threshold mantém CLOSED"""
        cb = AsyncCircuitBreaker(failure_threshold=3)
        async with cb._lock:
            cb._state = CircuitState.CLOSED

        await cb.record_failure()
        assert cb.state == CircuitState.CLOSED
        assert cb._failure_count == 1

        await cb.record_failure()
        assert cb.state == CircuitState.CLOSED
        assert cb._failure_count == 2

    @pytest.mark.asyncio
    async def test_record_failure_at_threshold(self):
        """Falhas no threshold transiciona para OPEN"""
        cb = AsyncCircuitBreaker(failure_threshold=3)
        async with cb._lock:
            cb._state = CircuitState.CLOSED

        await cb.record_failure()
        await cb.record_failure()
        await cb.record_failure()

        assert cb.state == CircuitState.OPEN
        assert cb._failure_count == 3

    @pytest.mark.asyncio
    async def test_record_failure_in_half_open(self):
        """Falha em HALF_OPEN volta para OPEN"""
        cb = AsyncCircuitBreaker()
        async with cb._lock:
            cb._state = CircuitState.HALF_OPEN

        await cb.record_failure()

        assert cb.state == CircuitState.OPEN

    @pytest.mark.asyncio
    async def test_success_resets_failure_count(self):
        """Sucesso reseta contador de falhas"""
        cb = AsyncCircuitBreaker(failure_threshold=3)
        async with cb._lock:
            cb._state = CircuitState.CLOSED

        await cb.record_failure()
        await cb.record_failure()
        assert cb._failure_count == 2

        await cb.record_success()
        assert cb._failure_count == 0

        # Precisa de 3 novas falhas para abrir
        await cb.record_failure()
        await cb.record_failure()
        assert cb.state == CircuitState.CLOSED


class TestCircuitBreakerShouldAttempt:
    """Testes do método should_attempt"""

    @pytest.mark.asyncio
    async def test_should_attempt_when_closed(self):
        """CLOSED sempre permite tentativas"""
        cb = AsyncCircuitBreaker()
        async with cb._lock:
            cb._state = CircuitState.CLOSED

        assert await cb.should_attempt() is True

    @pytest.mark.asyncio
    async def test_should_attempt_when_open_before_interval(self):
        """OPEN não permite antes do retry_interval"""
        cb = AsyncCircuitBreaker(retry_interval=10.0)
        async with cb._lock:
            cb._state = CircuitState.OPEN
            cb._last_failure_time = time.time()  # Use time.time() not asyncio

        # Need to wait a tiny bit to ensure time has passed
        await asyncio.sleep(0.001)
        
        assert await cb.should_attempt() is False

    @pytest.mark.asyncio
    async def test_should_attempt_when_open_after_interval(self):
        """OPEN permite após retry_interval e vai para HALF_OPEN"""
        cb = AsyncCircuitBreaker(retry_interval=0.01)

        async with cb._lock:
            cb._state = CircuitState.OPEN
            cb._last_failure_time = time.time() - 1  # 1 segundo atrás

        assert await cb.should_attempt() is True
        assert cb.state == CircuitState.HALF_OPEN

    @pytest.mark.asyncio
    async def test_should_attempt_when_half_open(self):
        """HALF_OPEN permite uma tentativa"""
        cb = AsyncCircuitBreaker()
        async with cb._lock:
            cb._state = CircuitState.HALF_OPEN

        assert await cb.should_attempt() is True


class TestCircuitBreakerStatus:
    """Testes do método get_status"""

    def test_get_status_structure(self):
        """Testa estrutura do status"""
        cb = AsyncCircuitBreaker(name="test", retry_interval=30.0)
        cb._state = CircuitState.CLOSED
        cb._failure_count = 2

        status = cb.get_status()

        assert status["name"] == "test"
        assert status["state"] == "closed"
        assert status["is_available"] is True
        assert status["failure_count"] == 2
        assert "last_failure_time" in status
        assert "last_success_time" in status

    def test_is_available_property(self):
        """Testa propriedade is_available"""
        cb = AsyncCircuitBreaker()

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
        cb = AsyncCircuitBreaker()

        await cb.start_background_recovery()

        assert cb._recovery_task is not None
        assert not cb._recovery_task.done()

        await cb.stop_background_recovery()
        assert cb._recovery_task is None

    @pytest.mark.asyncio
    async def test_background_recovery_recovers_service(self):
        """Testa que background recovery reconecta serviço"""
        cb = AsyncCircuitBreaker(retry_interval=0.05)
        cb._state = CircuitState.OPEN

        async def health_check():
            return True

        cb._health_check_fn = health_check

        await cb.start_background_recovery()

        # Espera recovery acontecer
        await asyncio.sleep(0.15)

        assert cb.state == CircuitState.CLOSED

        await cb.stop_background_recovery()

    @pytest.mark.asyncio
    async def test_background_recovery_ignores_closed_state(self):
        """Background recovery não faz nada se já CLOSED"""
        cb = AsyncCircuitBreaker(retry_interval=0.05)
        cb._state = CircuitState.CLOSED

        call_count = 0

        async def health_check():
            nonlocal call_count
            call_count += 1
            return True

        cb._health_check_fn = health_check

        await cb.start_background_recovery()
        await asyncio.sleep(0.15)

        # Não deve chamar health check se já está CLOSED
        assert call_count == 0

        await cb.stop_background_recovery()

    @pytest.mark.asyncio
    async def test_stop_cancels_task(self):
        """Testa que stop cancela a task"""
        cb = AsyncCircuitBreaker(retry_interval=60.0)

        await cb.start_background_recovery()
        task = cb._recovery_task

        await cb.stop_background_recovery()

        assert task.cancelled() or task.done()
        assert cb._recovery_task is None