"""
Circuit Breaker Pattern Implementation para MLflow

Estados:
- CLOSED: MLflow disponível, operação normal
- OPEN: MLflow indisponível, usa fallback, tenta reconectar periodicamente
- HALF_OPEN: Testando se MLflow voltou
"""

import asyncio
import logging
import time
from collections.abc import Callable
from enum import Enum
from threading import Lock

logger = logging.getLogger(__name__)


class CircuitState(Enum):
    """Estados do circuit breaker"""

    CLOSED = "closed"  # Funcionando normalmente
    OPEN = "open"  # Falha detectada, usando fallback
    HALF_OPEN = "half_open"  # Testando recuperação


class CircuitBreaker:
    """
    Circuit Breaker com recovery automático.

    Gerencia conexão com serviços externos (MLflow) com:
    - Retry com backoff no startup
    - Transição automática de estados
    - Recovery periódico em background
    """

    def __init__(
        self,
        name: str = "mlflow",
        retry_interval: float = 30.0,
        startup_retries: int = 5,
        startup_delay: float = 2.0,
        failure_threshold: int = 3,
    ):
        """
        Args:
            name: Nome do serviço (para logging)
            retry_interval: Segundos entre tentativas quando OPEN
            startup_retries: Número de tentativas no startup
            startup_delay: Delay inicial entre retries (backoff exponencial)
            failure_threshold: Falhas consecutivas para abrir circuito
        """
        self.name = name
        self.retry_interval = retry_interval
        self.startup_retries = startup_retries
        self.startup_delay = startup_delay
        self.failure_threshold = failure_threshold

        self._state = CircuitState.OPEN
        self._failure_count = 0
        self._last_failure_time: float = 0
        self._last_success_time: float = 0
        self._lock = Lock()

        # Background recovery task
        self._recovery_task: asyncio.Task | None = None
        self._health_check_fn: Callable[[], bool] | None = None

        logger.info(
            f"CircuitBreaker[{name}] initialized: "
            f"retry_interval={retry_interval}s, "
            f"startup_retries={startup_retries}, "
            f"failure_threshold={failure_threshold}"
        )

    @property
    def state(self) -> CircuitState:
        """Estado atual do circuit breaker"""
        return self._state

    @property
    def is_available(self) -> bool:
        """Serviço está disponível para uso?"""
        return self._state == CircuitState.CLOSED

    def startup_with_retry(self, health_check: Callable[[], bool]) -> bool:
        """
        Tenta conectar ao serviço no startup com retry e backoff exponencial.

        Args:
            health_check: Função que retorna True se serviço está disponível

        Returns:
            True se conexão estabelecida, False caso contrário
        """
        self._health_check_fn = health_check

        for attempt in range(1, self.startup_retries + 1):
            delay = self.startup_delay * (2 ** (attempt - 1))  # Backoff exponencial

            logger.info(
                f"CircuitBreaker[{self.name}] startup attempt {attempt}/{self.startup_retries}"
            )

            try:
                if health_check():
                    self._transition_to(CircuitState.CLOSED)
                    logger.info(
                        f"✅ CircuitBreaker[{self.name}] connected on attempt {attempt}"
                    )
                    return True
            except Exception as e:
                logger.warning(
                    f"CircuitBreaker[{self.name}] attempt {attempt} failed: {e}"
                )

            if attempt < self.startup_retries:
                logger.info(f"CircuitBreaker[{self.name}] waiting {delay:.1f}s...")
                time.sleep(delay)

        # Todas tentativas falharam
        self._transition_to(CircuitState.OPEN)
        logger.warning(
            f"⚠️ CircuitBreaker[{self.name}] OPEN after {self.startup_retries} attempts. "
            f"Will retry every {self.retry_interval}s"
        )
        return False

    def record_success(self) -> None:
        """Registra operação bem-sucedida"""
        with self._lock:
            self._failure_count = 0
            self._last_success_time = time.time()

            if self._state == CircuitState.HALF_OPEN:
                self._transition_to(CircuitState.CLOSED)
                logger.info(f"✅ CircuitBreaker[{self.name}] recovered - CLOSED")

    def record_failure(self) -> None:
        """Registra falha de operação"""
        with self._lock:
            self._failure_count += 1
            self._last_failure_time = time.time()

            if self._state == CircuitState.CLOSED:
                if self._failure_count >= self.failure_threshold:
                    self._transition_to(CircuitState.OPEN)
                    logger.warning(
                        f"⚠️ CircuitBreaker[{self.name}] OPEN after "
                        f"{self._failure_count} consecutive failures"
                    )

            elif self._state == CircuitState.HALF_OPEN:
                self._transition_to(CircuitState.OPEN)
                logger.warning(
                    f"⚠️ CircuitBreaker[{self.name}] recovery failed - back to OPEN"
                )

    def should_attempt(self) -> bool:
        """
        Verifica se deve tentar operação.

        Returns:
            True se deve tentar (CLOSED ou HALF_OPEN), False se OPEN
        """
        with self._lock:
            if self._state == CircuitState.CLOSED:
                return True

            if self._state == CircuitState.OPEN:
                # Verifica se passou tempo suficiente para tentar recovery
                elapsed = time.time() - self._last_failure_time
                if elapsed >= self.retry_interval:
                    self._transition_to(CircuitState.HALF_OPEN)
                    logger.info(
                        f"CircuitBreaker[{self.name}] HALF_OPEN - testing recovery"
                    )
                    return True
                return False

            # HALF_OPEN - permite uma tentativa
            return True

    def _transition_to(self, new_state: CircuitState) -> None:
        """Transição interna de estado (deve ser chamada com lock)"""
        old_state = self._state
        self._state = new_state

        if old_state != new_state:
            logger.debug(
                f"CircuitBreaker[{self.name}] {old_state.value} → {new_state.value}"
            )

    async def start_background_recovery(self) -> None:
        """Inicia task de recovery em background"""
        if self._recovery_task is not None:
            return

        self._recovery_task = asyncio.create_task(self._recovery_loop())
        logger.info(f"CircuitBreaker[{self.name}] background recovery started")

    async def stop_background_recovery(self) -> None:
        """Para task de recovery"""
        if self._recovery_task is not None:
            self._recovery_task.cancel()
            try:
                await self._recovery_task
            except asyncio.CancelledError:
                pass
            self._recovery_task = None
            logger.info(f"CircuitBreaker[{self.name}] background recovery stopped")

    async def _recovery_loop(self) -> None:
        """Loop de recovery em background"""
        while True:
            try:
                await asyncio.sleep(self.retry_interval)

                if self._state != CircuitState.OPEN:
                    continue

                if self._health_check_fn is None:
                    continue

                logger.debug(
                    f"CircuitBreaker[{self.name}] attempting background recovery"
                )

                try:
                    if self._health_check_fn():
                        with self._lock:
                            self._transition_to(CircuitState.CLOSED)
                            self._failure_count = 0
                        logger.info(
                            f"✅ CircuitBreaker[{self.name}] recovered via background check"
                        )
                except Exception as e:
                    logger.debug(
                        f"CircuitBreaker[{self.name}] recovery check failed: {e}"
                    )

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"CircuitBreaker[{self.name}] recovery loop error: {e}")

    def get_status(self) -> dict:
        """Retorna status detalhado do circuit breaker"""
        with self._lock:
            return {
                "name": self.name,
                "state": self._state.value,
                "is_available": self.is_available,
                "failure_count": self._failure_count,
                "last_failure_time": self._last_failure_time,
                "last_success_time": self._last_success_time,
                "retry_interval": self.retry_interval,
            }

    def __repr__(self) -> str:
        return f"CircuitBreaker({self.name}, state={self._state.value})"
