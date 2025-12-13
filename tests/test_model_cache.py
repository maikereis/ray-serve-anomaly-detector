"""
Tests for AsyncModelCache
"""

import time
from unittest.mock import Mock

import pytest

from src.async_cache import AsyncModelCache


class TestModelCacheInitialization:
    """Tests for cache initialization"""

    def test_default_initialization(self):
        """Test cache with default values"""
        cache = AsyncModelCache()
        assert cache.max_size == 10
        assert cache.ttl_seconds == 3600.0
        assert cache.hits == 0
        assert cache.misses == 0
        assert cache.evictions == 0
        assert cache.expirations == 0
        assert len(cache) == 0

    def test_custom_initialization(self):
        """Test cache with custom values"""
        cache = AsyncModelCache(max_size=5, ttl_seconds=1800.0)
        assert cache.max_size == 5
        assert cache.ttl_seconds == 1800.0

    def test_invalid_max_size(self):
        """Test that zero or negative max_size raises error"""
        with pytest.raises(ValueError, match="max_size must be positive"):
            AsyncModelCache(max_size=0)

        with pytest.raises(ValueError, match="max_size must be positive"):
            AsyncModelCache(max_size=-1)

    def test_invalid_ttl(self):
        """Test that zero or negative ttl raises error"""
        with pytest.raises(ValueError, match="ttl_seconds must be positive"):
            AsyncModelCache(ttl_seconds=0)

        with pytest.raises(ValueError, match="ttl_seconds must be positive"):
            AsyncModelCache(ttl_seconds=-1)


class TestModelCacheBasicOperations:
    """Tests for basic cache operations"""

    @pytest.mark.asyncio
    async def test_put_and_get(self):
        """Test adding and retrieving items"""
        cache = AsyncModelCache(max_size=5)
        model = "test_model"

        await cache.put("key1", model)
        result = await cache.get("key1")

        assert result == model
        assert cache.hits == 1
        assert cache.misses == 0

    @pytest.mark.asyncio
    async def test_get_nonexistent_key(self):
        """Test getting a key that doesn't exist"""
        cache = AsyncModelCache()
        result = await cache.get("nonexistent")

        assert result is None
        assert cache.misses == 1
        assert cache.hits == 0

    @pytest.mark.asyncio
    async def test_put_overwrites_existing(self):
        """Test that putting same key overwrites"""
        cache = AsyncModelCache()
        await cache.put("key1", "model_v1")
        await cache.put("key1", "model_v2")

        result = await cache.get("key1")
        assert result == "model_v2"
        assert len(cache) == 1

    @pytest.mark.asyncio
    async def test_multiple_items(self):
        """Test multiple items in cache"""
        cache = AsyncModelCache(max_size=5)

        for i in range(3):
            await cache.put(f"key{i}", f"model{i}")

        assert len(cache) == 3
        assert await cache.get("key0") == "model0"
        assert await cache.get("key1") == "model1"
        assert await cache.get("key2") == "model2"


class TestModelCacheLRU:
    """Tests for LRU eviction policy"""

    @pytest.mark.asyncio
    async def test_lru_eviction(self):
        """Test that least recently used item is evicted"""
        cache = AsyncModelCache(max_size=3)

        # Fill cache
        await cache.put("key1", "model1")
        await cache.put("key2", "model2")
        await cache.put("key3", "model3")

        # Access key1 (makes it most recent)
        await cache.get("key1")

        # Add new item - should evict key2 (oldest)
        await cache.put("key4", "model4")

        assert await cache.get("key1") == "model1"  # Still there
        assert await cache.get("key2") is None  # Evicted
        assert await cache.get("key3") == "model3"  # Still there
        assert await cache.get("key4") == "model4"  # New item

        assert cache.evictions == 1

    @pytest.mark.asyncio
    async def test_lru_order_maintained(self):
        """Test that LRU order is properly maintained"""
        cache = AsyncModelCache(max_size=3)

        await cache.put("key1", "model1")
        await cache.put("key2", "model2")
        await cache.put("key3", "model3")

        # Access in specific order
        await cache.get("key2")  # key2 becomes most recent
        await cache.get("key1")  # key1 becomes most recent
        # key3 is now least recent

        # Add new item - should evict key3
        await cache.put("key4", "model4")

        assert await cache.get("key3") is None  # Evicted
        assert await cache.get("key1") == "model1"
        assert await cache.get("key2") == "model2"
        assert await cache.get("key4") == "model4"

    @pytest.mark.asyncio
    async def test_put_existing_key_updates_order(self):
        """Test that putting existing key updates LRU order"""
        cache = AsyncModelCache(max_size=2)

        await cache.put("key1", "model1")
        await cache.put("key2", "model2")

        # Update key1 (makes it most recent)
        await cache.put("key1", "model1_updated")

        # Add new item - should evict key2
        await cache.put("key3", "model3")

        assert await cache.get("key1") == "model1_updated"
        assert await cache.get("key2") is None  # Evicted
        assert await cache.get("key3") == "model3"


class TestModelCacheTTL:
    """Tests for TTL (Time To Live) functionality"""

    @pytest.mark.asyncio
    async def test_ttl_expiration(self):
        """Test that items expire after TTL"""
        cache = AsyncModelCache(max_size=5, ttl_seconds=0.1)

        await cache.put("key1", "model1")
        assert await cache.get("key1") == "model1"

        # Wait for expiration
        time.sleep(0.15)

        assert await cache.get("key1") is None
        assert cache.expirations == 1

    @pytest.mark.asyncio
    async def test_ttl_not_expired(self):
        """Test that items don't expire before TTL"""
        cache = AsyncModelCache(max_size=5, ttl_seconds=10.0)

        await cache.put("key1", "model1")
        assert await cache.get("key1") == "model1"

        # Wait less than TTL
        time.sleep(0.05)

        assert await cache.get("key1") == "model1"
        assert cache.expirations == 0

    @pytest.mark.asyncio
    async def test_expired_item_removed_from_cache(self):
        """Test that expired items are removed from internal structures"""
        cache = AsyncModelCache(max_size=5, ttl_seconds=0.1)

        await cache.put("key1", "model1")
        assert len(cache) == 1

        time.sleep(0.15)
        await cache.get("key1")  # Triggers expiration check

        assert len(cache) == 0


class TestModelCacheInvalidation:
    """Tests for cache invalidation"""

    @pytest.mark.asyncio
    async def test_invalidate_existing_key(self):
        """Test invalidating an existing key"""
        cache = AsyncModelCache()
        await cache.put("key1", "model1")

        result = await cache.delete("key1")
        assert result is True
        assert await cache.get("key1") is None

    @pytest.mark.asyncio
    async def test_invalidate_nonexistent_key(self):
        """Test invalidating a key that doesn't exist"""
        cache = AsyncModelCache()
        result = await cache.delete("nonexistent")
        assert result is False

    @pytest.mark.asyncio
    async def test_invalidate_removes_from_structures(self):
        """Test that invalidation removes from all internal structures"""
        cache = AsyncModelCache(max_size=3)

        await cache.put("key1", "model1")
        await cache.put("key2", "model2")
        assert len(cache) == 2

        await cache.delete("key1")
        assert len(cache) == 1


class TestModelCacheClear:
    """Tests for clearing the cache"""

    @pytest.mark.asyncio
    async def test_clear_empty_cache(self):
        """Test clearing an empty cache"""
        cache = AsyncModelCache()
        await cache.clear()
        assert len(cache) == 0

    @pytest.mark.asyncio
    async def test_clear_with_items(self):
        """Test clearing cache with items"""
        cache = AsyncModelCache()
        await cache.put("key1", "model1")
        await cache.put("key2", "model2")

        await cache.clear()
        assert len(cache) == 0
        assert await cache.get("key1") is None
        assert await cache.get("key2") is None

    @pytest.mark.asyncio
    async def test_clear_resets_metrics(self):
        """Test that clear resets all metrics"""
        cache = AsyncModelCache(max_size=2)
        await cache.put("key1", "model1")
        await cache.put("key2", "model2")
        await cache.put("key3", "model3")  # Eviction

        await cache.get("key1")
        await cache.get("nonexistent")

        await cache.clear()

        assert cache.hits == 0
        assert cache.misses == 0
        assert cache.evictions == 0
        assert cache.expirations == 0


class TestModelCacheStats:
    """Tests for cache statistics"""

    @pytest.mark.asyncio
    async def test_get_stats_empty_cache(self):
        """Test stats for empty cache"""
        cache = AsyncModelCache(max_size=10)
        stats = cache.get_stats()

        assert stats["size"] == 0
        assert stats["max_size"] == 10
        assert stats["hits"] == 0
        assert stats["misses"] == 0
        assert stats["evictions"] == 0
        assert stats["expirations"] == 0
        assert stats["hit_rate"] == "0.0%"
        assert stats["keys"] == []

    @pytest.mark.asyncio
    async def test_get_stats_with_operations(self):
        """Test stats after various operations"""
        cache = AsyncModelCache(max_size=2)

        # 2 puts
        await cache.put("key1", "model1")
        await cache.put("key2", "model2")

        # 1 hit
        await cache.get("key1")

        # 1 miss
        await cache.get("nonexistent")

        # 1 eviction
        await cache.put("key3", "model3")

        stats = cache.get_stats()

        assert stats["size"] == 2
        assert stats["hits"] == 1
        assert stats["misses"] == 1
        assert stats["evictions"] == 1
        assert stats["hit_rate"] == "50.0%"
        assert len(stats["keys"]) == 2

    @pytest.mark.asyncio
    async def test_hit_rate_calculation(self):
        """Test hit rate calculation"""
        cache = AsyncModelCache()

        # 3 hits, 1 miss = 75% hit rate
        await cache.put("key1", "model1")
        await cache.get("key1")  # hit
        await cache.get("key1")  # hit
        await cache.get("key1")  # hit
        await cache.get("nonexistent")  # miss

        stats = cache.get_stats()
        assert stats["hit_rate"] == "75.0%"


class TestModelCacheHelperMethods:
    """Tests for helper methods"""

    @pytest.mark.asyncio
    async def test_get_size(self):
        """Test length"""
        cache = AsyncModelCache()
        assert len(cache) == 0

        await cache.put("key1", "model1")
        assert len(cache) == 1

        await cache.put("key2", "model2")
        assert len(cache) == 2


class TestModelCacheRepr:
    """Tests for string representation"""

    @pytest.mark.asyncio
    async def test_repr(self):
        """Test __repr__ method"""
        cache = AsyncModelCache(max_size=5)
        await cache.put("key1", "model1")
        await cache.get("key1")
        await cache.get("nonexistent")

        repr_str = repr(cache)
        assert "AsyncModelCache" in repr_str
        assert "1/5" in repr_str
        assert "hits=1" in repr_str
        assert "misses=1" in repr_str


class TestModelCacheEdgeCases:
    """Tests for edge cases"""

    @pytest.mark.asyncio
    async def test_single_item_cache(self):
        """Test cache with max_size=1"""
        cache = AsyncModelCache(max_size=1)

        await cache.put("key1", "model1")
        assert await cache.get("key1") == "model1"

        await cache.put("key2", "model2")
        assert await cache.get("key1") is None  # Evicted
        assert await cache.get("key2") == "model2"

    @pytest.mark.asyncio
    async def test_many_evictions(self):
        """Test multiple evictions"""
        cache = AsyncModelCache(max_size=2)

        for i in range(10):
            await cache.put(f"key{i}", f"model{i}")

        assert len(cache) == 2
        assert cache.evictions == 8

    @pytest.mark.asyncio
    async def test_accessing_same_key_multiple_times(self):
        """Test that accessing same key multiple times increments hits"""
        cache = AsyncModelCache()
        await cache.put("key1", "model1")

        for _ in range(5):
            await cache.get("key1")

        assert cache.hits == 5
        assert cache.misses == 0

    @pytest.mark.asyncio
    async def test_put_with_none_model(self):
        """Test that None can be stored as a model"""
        cache = AsyncModelCache()
        await cache.put("key1", None)

        result = await cache.get("key1")
        assert result is None
        assert cache.hits == 1  # Should count as hit

    @pytest.mark.asyncio
    async def test_complex_objects(self):
        """Test caching complex objects"""
        cache = AsyncModelCache()
        model1 = Mock(name="model1")
        model2 = Mock(name="model2")

        await cache.put("key1", model1)
        await cache.put("key2", model2)

        assert await cache.get("key1") == model1
        assert await cache.get("key2") == model2
