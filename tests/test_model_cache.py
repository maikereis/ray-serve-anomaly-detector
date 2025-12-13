"""
Tests for ModelCache
"""

import time
from unittest.mock import Mock

import pytest

from src.cache import ModelCache


class TestModelCacheInitialization:
    """Tests for cache initialization"""

    def test_default_initialization(self):
        """Test cache with default values"""
        cache = ModelCache()
        assert cache.max_size == 10
        assert cache.ttl_seconds == 3600.0
        assert cache.hits == 0
        assert cache.misses == 0
        assert cache.evictions == 0
        assert cache.expirations == 0
        assert len(cache) == 0

    def test_custom_initialization(self):
        """Test cache with custom values"""
        cache = ModelCache(max_size=5, ttl_seconds=1800.0)
        assert cache.max_size == 5
        assert cache.ttl_seconds == 1800.0

    def test_invalid_max_size(self):
        """Test that zero or negative max_size raises error"""
        with pytest.raises(ValueError, match="max_size must be positive"):
            ModelCache(max_size=0)

        with pytest.raises(ValueError, match="max_size must be positive"):
            ModelCache(max_size=-1)

    def test_invalid_ttl(self):
        """Test that zero or negative ttl raises error"""
        with pytest.raises(ValueError, match="ttl_seconds must be positive"):
            ModelCache(ttl_seconds=0)

        with pytest.raises(ValueError, match="ttl_seconds must be positive"):
            ModelCache(ttl_seconds=-1)


class TestModelCacheBasicOperations:
    """Tests for basic cache operations"""

    def test_put_and_get(self):
        """Test adding and retrieving items"""
        cache = ModelCache[str](max_size=5)
        model = "test_model"

        cache.put("key1", model)
        assert cache.get("key1") == model
        assert cache.hits == 1
        assert cache.misses == 0

    def test_get_nonexistent_key(self):
        """Test getting a key that doesn't exist"""
        cache = ModelCache()
        assert cache.get("nonexistent") is None
        assert cache.misses == 1
        assert cache.hits == 0

    def test_put_overwrites_existing(self):
        """Test that putting same key overwrites"""
        cache = ModelCache()
        cache.put("key1", "model_v1")
        cache.put("key1", "model_v2")

        assert cache.get("key1") == "model_v2"
        assert len(cache) == 1

    def test_multiple_items(self):
        """Test multiple items in cache"""
        cache = ModelCache(max_size=5)

        for i in range(3):
            cache.put(f"key{i}", f"model{i}")

        assert len(cache) == 3
        assert cache.get("key0") == "model0"
        assert cache.get("key1") == "model1"
        assert cache.get("key2") == "model2"


class TestModelCacheLRU:
    """Tests for LRU eviction policy"""

    def test_lru_eviction(self):
        """Test that least recently used item is evicted"""
        cache = ModelCache(max_size=3)

        # Fill cache
        cache.put("key1", "model1")
        cache.put("key2", "model2")
        cache.put("key3", "model3")

        # Access key1 (makes it most recent)
        cache.get("key1")

        # Add new item - should evict key2 (oldest)
        cache.put("key4", "model4")

        assert cache.get("key1") == "model1"  # Still there
        assert cache.get("key2") is None  # Evicted
        assert cache.get("key3") == "model3"  # Still there
        assert cache.get("key4") == "model4"  # New item

        assert cache.evictions == 1

    def test_lru_order_maintained(self):
        """Test that LRU order is properly maintained"""
        cache = ModelCache(max_size=3)

        cache.put("key1", "model1")
        cache.put("key2", "model2")
        cache.put("key3", "model3")

        # Access in specific order
        cache.get("key2")  # key2 becomes most recent
        cache.get("key1")  # key1 becomes most recent
        # key3 is now least recent

        # Add new item - should evict key3
        cache.put("key4", "model4")

        assert cache.get("key3") is None  # Evicted
        assert cache.get("key1") == "model1"
        assert cache.get("key2") == "model2"
        assert cache.get("key4") == "model4"

    def test_put_existing_key_updates_order(self):
        """Test that putting existing key updates LRU order"""
        cache = ModelCache(max_size=2)

        cache.put("key1", "model1")
        cache.put("key2", "model2")

        # Update key1 (makes it most recent)
        cache.put("key1", "model1_updated")

        # Add new item - should evict key2
        cache.put("key3", "model3")

        assert cache.get("key1") == "model1_updated"
        assert cache.get("key2") is None  # Evicted
        assert cache.get("key3") == "model3"


class TestModelCacheTTL:
    """Tests for TTL (Time To Live) functionality"""

    def test_ttl_expiration(self):
        """Test that items expire after TTL"""
        cache = ModelCache(max_size=5, ttl_seconds=0.1)  # 100ms TTL

        cache.put("key1", "model1")
        assert cache.get("key1") == "model1"

        # Wait for expiration
        time.sleep(0.15)

        assert cache.get("key1") is None
        assert cache.expirations == 1

    def test_ttl_not_expired(self):
        """Test that items don't expire before TTL"""
        cache = ModelCache(max_size=5, ttl_seconds=10.0)  # 10s TTL

        cache.put("key1", "model1")
        assert cache.get("key1") == "model1"

        # Wait less than TTL
        time.sleep(0.05)

        assert cache.get("key1") == "model1"
        assert cache.expirations == 0

    def test_expired_item_removed_from_cache(self):
        """Test that expired items are removed from internal structures"""
        cache = ModelCache(max_size=5, ttl_seconds=0.1)

        cache.put("key1", "model1")
        assert len(cache) == 1

        time.sleep(0.15)
        cache.get("key1")  # Triggers expiration check

        assert len(cache) == 0


class TestModelCacheInvalidation:
    """Tests for cache invalidation"""

    def test_invalidate_existing_key(self):
        """Test invalidating an existing key"""
        cache = ModelCache()
        cache.put("key1", "model1")

        result = cache.invalidate("key1")
        assert result is True
        assert cache.get("key1") is None

    def test_invalidate_nonexistent_key(self):
        """Test invalidating a key that doesn't exist"""
        cache = ModelCache()
        result = cache.invalidate("nonexistent")
        assert result is False

    def test_invalidate_removes_from_structures(self):
        """Test that invalidation removes from all internal structures"""
        cache = ModelCache(max_size=3)

        cache.put("key1", "model1")
        cache.put("key2", "model2")
        assert len(cache) == 2

        cache.invalidate("key1")
        assert len(cache) == 1
        assert "key1" not in cache._access_order


class TestModelCacheClear:
    """Tests for clearing the cache"""

    def test_clear_empty_cache(self):
        """Test clearing an empty cache"""
        cache = ModelCache()
        cache.clear()
        assert len(cache) == 0

    def test_clear_with_items(self):
        """Test clearing cache with items"""
        cache = ModelCache()
        cache.put("key1", "model1")
        cache.put("key2", "model2")

        cache.clear()
        assert len(cache) == 0
        assert cache.get("key1") is None
        assert cache.get("key2") is None

    def test_clear_resets_metrics(self):
        """Test that clear resets all metrics"""
        cache = ModelCache(max_size=2)
        cache.put("key1", "model1")
        cache.put("key2", "model2")
        cache.put("key3", "model3")  # Eviction

        cache.get("key1")
        cache.get("nonexistent")

        cache.clear()

        assert cache.hits == 0
        assert cache.misses == 0
        assert cache.evictions == 0
        assert cache.expirations == 0


class TestModelCacheContains:
    """Tests for contains/membership testing"""

    def test_contains_existing_key(self):
        """Test that contains returns True for existing key"""
        cache = ModelCache()
        cache.put("key1", "model1")

        assert cache.contains("key1")
        assert "key1" in cache

    def test_contains_nonexistent_key(self):
        """Test that contains returns False for nonexistent key"""
        cache = ModelCache()
        assert not cache.contains("nonexistent")
        assert "nonexistent" not in cache

    def test_contains_expired_key(self):
        """Test that contains returns False for expired key"""
        cache = ModelCache(ttl_seconds=0.1)
        cache.put("key1", "model1")

        time.sleep(0.15)

        assert not cache.contains("key1")
        assert "key1" not in cache


class TestModelCacheStats:
    """Tests for cache statistics"""

    def test_get_stats_empty_cache(self):
        """Test stats for empty cache"""
        cache = ModelCache(max_size=10)
        stats = cache.get_stats()

        assert stats["size"] == 0
        assert stats["max_size"] == 10
        assert stats["hits"] == 0
        assert stats["misses"] == 0
        assert stats["evictions"] == 0
        assert stats["expirations"] == 0
        assert stats["hit_rate"] == "0.0%"
        assert stats["keys"] == []

    def test_get_stats_with_operations(self):
        """Test stats after various operations"""
        cache = ModelCache(max_size=2)

        # 2 puts
        cache.put("key1", "model1")
        cache.put("key2", "model2")

        # 1 hit
        cache.get("key1")

        # 1 miss
        cache.get("nonexistent")

        # 1 eviction
        cache.put("key3", "model3")

        stats = cache.get_stats()

        assert stats["size"] == 2
        assert stats["hits"] == 1
        assert stats["misses"] == 1
        assert stats["evictions"] == 1
        assert stats["hit_rate"] == "50.0%"
        assert len(stats["keys"]) == 2

    def test_hit_rate_calculation(self):
        """Test hit rate calculation"""
        cache = ModelCache()

        # 3 hits, 1 miss = 75% hit rate
        cache.put("key1", "model1")
        cache.get("key1")  # hit
        cache.get("key1")  # hit
        cache.get("key1")  # hit
        cache.get("nonexistent")  # miss

        stats = cache.get_stats()
        assert stats["hit_rate"] == "75.0%"


class TestModelCacheHelperMethods:
    """Tests for helper methods"""

    def test_get_size(self):
        """Test get_size method"""
        cache = ModelCache()
        assert cache.get_size() == 0

        cache.put("key1", "model1")
        assert cache.get_size() == 1

        cache.put("key2", "model2")
        assert cache.get_size() == 2

    def test_is_empty(self):
        """Test is_empty method"""
        cache = ModelCache()
        assert cache.is_empty()

        cache.put("key1", "model1")
        assert not cache.is_empty()

        cache.clear()
        assert cache.is_empty()

    def test_is_full(self):
        """Test is_full method"""
        cache = ModelCache(max_size=2)
        assert not cache.is_full()

        cache.put("key1", "model1")
        assert not cache.is_full()

        cache.put("key2", "model2")
        assert cache.is_full()

    def test_len(self):
        """Test __len__ method"""
        cache = ModelCache()
        assert len(cache) == 0

        cache.put("key1", "model1")
        assert len(cache) == 1


class TestModelCacheRepr:
    """Tests for string representation"""

    def test_repr(self):
        """Test __repr__ method"""
        cache = ModelCache(max_size=5)
        cache.put("key1", "model1")
        cache.get("key1")
        cache.get("nonexistent")

        repr_str = repr(cache)
        assert "ModelCache" in repr_str
        assert "1/5" in repr_str
        assert "hits=1" in repr_str
        assert "misses=1" in repr_str


class TestModelCacheEdgeCases:
    """Tests for edge cases"""

    def test_single_item_cache(self):
        """Test cache with max_size=1"""
        cache = ModelCache(max_size=1)

        cache.put("key1", "model1")
        assert cache.get("key1") == "model1"

        cache.put("key2", "model2")
        assert cache.get("key1") is None  # Evicted
        assert cache.get("key2") == "model2"

    def test_many_evictions(self):
        """Test multiple evictions"""
        cache = ModelCache(max_size=2)

        for i in range(10):
            cache.put(f"key{i}", f"model{i}")

        assert len(cache) == 2
        assert cache.evictions == 8

    def test_accessing_same_key_multiple_times(self):
        """Test that accessing same key multiple times increments hits"""
        cache = ModelCache()
        cache.put("key1", "model1")

        for _ in range(5):
            cache.get("key1")

        assert cache.hits == 5
        assert cache.misses == 0

    def test_put_with_none_model(self):
        """Test that None can be stored as a model"""
        cache = ModelCache[Mock | None]()
        cache.put("key1", None)

        assert cache.get("key1") is None
        assert cache.hits == 1  # Should count as hit

    def test_complex_objects(self):
        """Test caching complex objects"""
        cache = ModelCache[Mock]()
        model1 = Mock(name="model1")
        model2 = Mock(name="model2")

        cache.put("key1", model1)
        cache.put("key2", model2)

        assert cache.get("key1") == model1
        assert cache.get("key2") == model2


class TestModelCacheConcurrency:
    """Basic concurrency tests"""

    def test_concurrent_access_simulation(self):
        """Simulate concurrent access patterns"""
        cache = ModelCache(max_size=5)

        # Simulate pattern: put, get, put, get
        for i in range(10):
            cache.put(f"key{i % 5}", f"model{i}")
            cache.get(f"key{(i - 1) % 5}")

        # Should have 5 items (max_size)
        assert len(cache) == 5
        assert cache.hits > 0
        assert cache.evictions == 0
