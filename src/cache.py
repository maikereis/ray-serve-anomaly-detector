"""
Model Cache with LRU eviction and TTL
"""

import logging
import time
from abc import ABC, abstractmethod
from typing import Any

logger = logging.getLogger(__name__)


class Cache[T](ABC):
    @abstractmethod
    def get(self, key: str) -> T | None:
        pass

    @abstractmethod
    def put(self, key: str, value: T):
        pass

    @abstractmethod
    def invalidate(self, key: str) -> bool:
        pass

    @abstractmethod
    def clear(self) -> None:
        pass

    @abstractmethod
    def get_stats(self) -> dict[str, int]:
        pass


class ModelCache[T](Cache[T]):
    """
    Cache LRU para modelos MLflow com TTL e métricas.

    Reduz latência eliminando carregamentos repetidos do MLflow.
    Usa estratégia LRU (Least Recently Used) para eviction.

    Args:
        max_size: Número máximo de modelos em cache
        ttl_seconds: Tempo de vida do cache em segundos (default: 1 hora)

    Example:
        >>> cache = ModelCache[MyModel](max_size=10, ttl_seconds=3600)
        >>> cache.put("model_v1", model_instance)
        >>> model = cache.get("model_v1")
    """

    def __init__(self, max_size: int = 10, ttl_seconds: float = 3600.0) -> None:
        if max_size <= 0:
            raise ValueError("max_size must be positive")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")

        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._cache: dict[str, tuple[T, float]] = {}  # key -> (model, timestamp)
        self._access_order: list[str] = []  # LRU tracking

        # Métricas
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.expirations = 0

        logger.info(f"ModelCache initialized: max_size={max_size}, ttl={ttl_seconds}s")

    def get(self, key: str) -> T | None:
        """
        Busca modelo no cache.

        Args:
            key: Chave do modelo no cache

        Returns:
            Modelo se encontrado e válido, None caso contrário
        """
        if key not in self._cache:
            self.misses += 1
            logger.debug(f"Cache MISS: {key}")
            return None

        model, timestamp = self._cache[key]

        # Verifica TTL
        if time.time() - timestamp > self.ttl_seconds:
            logger.info(f"Cache expired for {key}, removing")
            self._remove(key)
            self.expirations += 1
            self.misses += 1
            return None

        # Atualiza ordem de acesso (move para o final = mais recente)
        self._access_order.remove(key)
        self._access_order.append(key)

        self.hits += 1
        logger.debug(f"Cache HIT: {key}")
        return model

    def put(self, key: str, model: T) -> None:
        """
        Adiciona modelo ao cache com LRU eviction.

        Args:
            key: Chave para armazenar o modelo
            model: Modelo a ser armazenado
        """
        # Remove modelo antigo se já existe
        if key in self._cache:
            self._remove(key)

        # LRU eviction se cache cheio
        if len(self._cache) >= self.max_size:
            oldest_key = self._access_order[0]
            logger.info(f"Cache full, evicting oldest: {oldest_key}")
            self._remove(oldest_key)
            self.evictions += 1

        # Adiciona novo modelo
        self._cache[key] = (model, time.time())
        self._access_order.append(key)

        logger.info(f"Cache PUT: {key} (size={len(self._cache)}/{self.max_size})")

    def _remove(self, key: str) -> None:
        """Remove modelo do cache"""
        if key in self._cache:
            del self._cache[key]
        if key in self._access_order:
            self._access_order.remove(key)

    def invalidate(self, key: str) -> bool:
        """
        Invalida entrada específica do cache.

        Args:
            key: Chave a ser invalidada

        Returns:
            True se a chave existia e foi removida, False caso contrário
        """
        if key in self._cache:
            logger.info(f"Cache invalidated: {key}")
            self._remove(key)
            return True
        return False

    def clear(self) -> None:
        """Limpa todo o cache e reseta métricas"""
        count = len(self._cache)
        logger.info(f"Cache cleared ({count} entries)")
        self._cache.clear()
        self._access_order.clear()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.expirations = 0

    def contains(self, key: str) -> bool:
        """
        Verifica se chave existe e está válida no cache.

        Args:
            key: Chave a verificar

        Returns:
            True se existe e está válida, False caso contrário
        """
        if key not in self._cache:
            return False

        _, timestamp = self._cache[key]
        is_expired = time.time() - timestamp > self.ttl_seconds

        if is_expired:
            self._remove(key)
            self.expirations += 1
            return False

        return True

    def get_stats(self) -> dict[str, Any]:
        """
        Retorna estatísticas detalhadas do cache.

        Returns:
            Dict com estatísticas incluindo hit rate, evictions, etc.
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

    def get_size(self) -> int:
        """Retorna número atual de entradas no cache"""
        return len(self._cache)

    def is_empty(self) -> bool:
        """Verifica se cache está vazio"""
        return len(self._cache) == 0

    def is_full(self) -> bool:
        """Verifica se cache está cheio"""
        return len(self._cache) >= self.max_size

    def __len__(self) -> int:
        """Retorna tamanho do cache"""
        return len(self._cache)

    def __contains__(self, key: str) -> bool:
        """Permite usar 'key in cache'"""
        return self.contains(key)

    def __repr__(self) -> str:
        return (
            f"ModelCache(size={len(self._cache)}/{self.max_size}, "
            f"hits={self.hits}, misses={self.misses})"
        )
