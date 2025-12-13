"""
Async Circuit Breaker Pattern (no thread blocking)
"""

import asyncio
import logging
import time
from collections.abc import Callable
from enum import Enum

logger = logging.getLogger(__name__)


class CircuitState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class AsyncCircuitBreaker:
    """
    Async circuit breaker with asyncio.Lock (no thread blocking).

    Key improvements:
    - asyncio.Lock instead of threading.Lock
    - Async health checks
    - No blocking in async context
    """

    def __init__(
        self,
        name: str = "mlflow",
        retry_interval: float = 30.0,
        startup_retries: int = 5,
        startup_delay: float = 2.0,
        failure_threshold: int = 3,
    ):
        self.name = name
        self.retry_interval = retry_interval
        self.startup_retries = startup_retries
        self.startup_delay = startup_delay
        self.failure_threshold = failure_threshold

        self._state = CircuitState.OPEN
        self._failure_count = 0
        self._last_failure_time: float = 0
        self._last_success_time: float = 0

        # Use asyncio.Lock instead of threading.Lock
        self._lock = asyncio.Lock()

        self._recovery_task: asyncio.Task | None = None
        self._health_check_fn: Callable[[], bool | asyncio.Future] | None = None

        logger.info(
            f"AsyncCircuitBreaker[{name}] initialized: "
            f"retry_interval={retry_interval}s, failure_threshold={failure_threshold}"
        )

    @property
    def state(self) -> CircuitState:
        return self._state

    @property
    def is_available(self) -> bool:
        return self._state == CircuitState.CLOSED

    async def startup_with_retry(self, health_check: Callable[[], bool]) -> bool:
        """
        Async startup with exponential backoff.
        Now uses asyncio.sleep instead of time.sleep.
        """
        self._health_check_fn = health_check

        for attempt in range(1, self.startup_retries + 1):
            delay = self.startup_delay * (2 ** (attempt - 1))

            logger.info(
                f"AsyncCircuitBreaker[{self.name}] startup attempt {attempt}/{self.startup_retries}"
            )

            try:
                # Health check might be sync or async
                result = health_check()
                if asyncio.iscoroutine(result):
                    success = await result
                else:
                    success = result

                if success:
                    await self._transition_to(CircuitState.CLOSED)
                    logger.info(f"✅ AsyncCircuitBreaker[{self.name}] connected")
                    return True
            except Exception as e:
                logger.warning(
                    f"AsyncCircuitBreaker[{self.name}] attempt {attempt} failed: {e}"
                )

            if attempt < self.startup_retries:
                logger.info(f"AsyncCircuitBreaker[{self.name}] waiting {delay:.1f}s...")
                await asyncio.sleep(delay)  # ASYNC sleep, not blocking!

        await self._transition_to(CircuitState.OPEN)
        logger.warning(
            f"⚠️ AsyncCircuitBreaker[{self.name}] OPEN after {self.startup_retries} attempts"
        )
        return False

    async def record_success(self) -> None:
        """Async success recording"""
        async with self._lock:
            self._failure_count = 0
            self._last_success_time = time.time()

            if self._state == CircuitState.HALF_OPEN:
                await self._transition_to(CircuitState.CLOSED)
                logger.info(f"✅ AsyncCircuitBreaker[{self.name}] recovered - CLOSED")

    async def record_failure(self) -> None:
        """Async failure recording"""
        async with self._lock:
            self._failure_count += 1
            self._last_failure_time = time.time()

            if self._state == CircuitState.CLOSED:
                if self._failure_count >= self.failure_threshold:
                    await self._transition_to(CircuitState.OPEN)
                    logger.warning(
                        f"⚠️ AsyncCircuitBreaker[{self.name}] OPEN after "
                        f"{self._failure_count} failures"
                    )

            elif self._state == CircuitState.HALF_OPEN:
                await self._transition_to(CircuitState.OPEN)
                logger.warning(f"⚠️ AsyncCircuitBreaker[{self.name}] recovery failed")

    async def should_attempt(self) -> bool:
        """Async check if should attempt operation"""
        async with self._lock:
            if self._state == CircuitState.CLOSED:
                return True

            if self._state == CircuitState.OPEN:
                elapsed = time.time() - self._last_failure_time
                if elapsed >= self.retry_interval:
                    await self._transition_to(CircuitState.HALF_OPEN)
                    logger.info(f"AsyncCircuitBreaker[{self.name}] HALF_OPEN - testing")
                    return True
                return False

            return True  # HALF_OPEN

    async def _transition_to(self, new_state: CircuitState) -> None:
        """Internal state transition (must be called with lock held)"""
        old_state = self._state
        self._state = new_state

        if old_state != new_state:
            logger.debug(
                f"AsyncCircuitBreaker[{self.name}] {old_state.value} → {new_state.value}"
            )

    async def start_background_recovery(self) -> None:
        """Start async recovery loop"""
        if self._recovery_task is not None:
            return

        self._recovery_task = asyncio.create_task(self._recovery_loop())
        logger.info(f"AsyncCircuitBreaker[{self.name}] background recovery started")

    async def stop_background_recovery(self) -> None:
        """Stop recovery loop"""
        if self._recovery_task is not None:
            self._recovery_task.cancel()
            try:
                await self._recovery_task
            except asyncio.CancelledError:
                pass
            self._recovery_task = None

    async def _recovery_loop(self) -> None:
        """Background recovery loop"""
        while True:
            try:
                await asyncio.sleep(self.retry_interval)

                if self._state != CircuitState.OPEN or self._health_check_fn is None:
                    continue

                logger.debug(f"AsyncCircuitBreaker[{self.name}] attempting recovery")

                try:
                    result = self._health_check_fn()
                    if asyncio.iscoroutine(result):
                        success = await result
                    else:
                        success = result

                    if success:
                        async with self._lock:
                            await self._transition_to(CircuitState.CLOSED)
                            self._failure_count = 0
                        logger.info(f"✅ AsyncCircuitBreaker[{self.name}] recovered")
                except Exception as e:
                    logger.debug(
                        f"AsyncCircuitBreaker[{self.name}] recovery failed: {e}"
                    )

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"AsyncCircuitBreaker[{self.name}] loop error: {e}")

    def get_status(self) -> dict:
        """Lock-free status read (safe for metrics)"""
        return {
            "name": self.name,
            "state": self._state.value,
            "is_available": self.is_available,
            "failure_count": self._failure_count,
            "last_failure_time": self._last_failure_time,
            "last_success_time": self._last_success_time,
        }
