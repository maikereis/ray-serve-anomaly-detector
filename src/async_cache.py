"""
Async Model Cache with asyncio locks (no thread blocking)
"""

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


class AsyncCache(ABC):
    @abstractmethod
    async def get(self, key: str) -> Any | None:
        pass

    @abstractmethod
    async def put(self, key: str, value: Any) -> None:
        pass

    @abstractmethod
    async def delete(self, key: str) -> bool:
        pass

    @abstractmethod
    async def clear(self) -> None:
        pass

    @abstractmethod
    def get_stats(self) -> dict[str, int]:
        pass


class AsyncModelCache(AsyncCache):
    """
    Async LRU cache with asyncio.Lock (no thread blocking).

    Key improvements:
    - asyncio.Lock instead of threading.Lock
    - No blocking operations in async context
    - Lock-free stats reading
    """

    def __init__(self, max_size: int = 10, ttl_seconds: float = 3600.0) -> None:
        if max_size <= 0:
            raise ValueError("max_size must be positive")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")

        self.max_size = max_size
        self.ttl_seconds = ttl_seconds

        # Use asyncio.Lock instead of threading.Lock
        self._lock = asyncio.Lock()
        self._cache: dict[str, tuple[Any, float]] = {}
        self._access_order: list[str] = []

        # Metrics (lock-free reads)
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.expirations = 0

        logger.info(
            f"AsyncModelCache initialized: max_size={max_size}, ttl={ttl_seconds}s"
        )

    async def get(self, key: str) -> Any | None:
        """Async cache get with asyncio.Lock"""
        async with self._lock:
            if key not in self._cache:
                self.misses += 1
                logger.debug(f"Cache MISS: {key}")
                return None

            model, timestamp = self._cache[key]

            # Check TTL
            if time.time() - timestamp > self.ttl_seconds:
                logger.info(f"Cache expired for {key}, removing")
                self._remove(key)
                self.expirations += 1
                self.misses += 1
                return None

            # Update LRU order
            self._access_order.remove(key)
            self._access_order.append(key)

            self.hits += 1
            logger.debug(f"Cache HIT: {key}")
            return model

    async def put(self, key: str, model: Any) -> None:
        """Async cache put with LRU eviction"""
        async with self._lock:
            # Remove old entry if exists
            if key in self._cache:
                self._remove(key)

            # LRU eviction if full
            if len(self._cache) >= self.max_size:
                oldest_key = self._access_order[0]
                logger.info(f"Cache full, evicting oldest: {oldest_key}")
                self._remove(oldest_key)
                self.evictions += 1

            # Add new model
            self._cache[key] = (model, time.time())
            self._access_order.append(key)

            logger.info(f"Cache PUT: {key} (size={len(self._cache)}/{self.max_size})")

    def _remove(self, key: str) -> None:
        """Internal remove (must be called with lock held)"""
        if key in self._cache:
            del self._cache[key]
        if key in self._access_order:
            self._access_order.remove(key)

    async def delete(self, key: str) -> bool:
        """Async delete"""
        async with self._lock:
            if key in self._cache:
                logger.info(f"Cache invalidated: {key}")
                self._remove(key)
                return True
            return False

    async def clear(self) -> None:
        """Async clear"""
        async with self._lock:
            count = len(self._cache)
            logger.info(f"Cache cleared ({count} entries)")
            self._cache.clear()
            self._access_order.clear()
            self.hits = 0
            self.misses = 0
            self.evictions = 0
            self.expirations = 0

    def get_stats(self) -> dict[str, Any]:
        """
        Lock-free stats reading (safe because only reads primitives).
        Called from metrics endpoints.
        """
        total = self.hits + self.misses
        hit_rate = (self.hits / total * 100) if total > 0 else 0

        return {
            "size": len(self._cache),
            "max_size": self.max_size,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "expirations": self.expirations,
            "hit_rate": f"{hit_rate:.1f}%",
            "keys": list(self._cache.keys()),
        }

    def __len__(self) -> int:
        return len(self._cache)

    def __repr__(self) -> str:
        return (
            f"AsyncModelCache(size={len(self._cache)}/{self.max_size}, "
            f"hits={self.hits}, misses={self.misses})"
        )
