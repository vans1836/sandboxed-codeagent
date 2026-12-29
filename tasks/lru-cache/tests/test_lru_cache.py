import time

import pytest

from lru_cache import LRUCache


def test_missing_key_returns_default():
    cache = LRUCache(2)
    assert cache.get("x") is None
    assert cache.get("x", 42) == 42


def test_put_then_get():
    cache = LRUCache(2)
    cache.put("a", 1)
    assert cache.get("a") == 1


def test_evicts_least_recently_used():
    cache = LRUCache(2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("c", 3)
    assert "a" not in cache
    assert cache.get("b") == 2
    assert cache.get("c") == 3


def test_get_refreshes_recency():
    cache = LRUCache(2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.get("a")
    cache.put("c", 3)
    assert "b" not in cache
    assert cache.get("a") == 1


def test_update_refreshes_recency_and_value():
    cache = LRUCache(2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("a", 10)
    cache.put("c", 3)
    assert cache.get("a") == 10
    assert "b" not in cache


def test_contains_does_not_change_recency():
    cache = LRUCache(2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert "a" in cache
    cache.put("c", 3)
    assert "a" not in cache


def test_len_never_exceeds_capacity():
    cache = LRUCache(3)
    for i in range(10):
        cache.put(i, i)
    assert len(cache) == 3


def test_capacity_one():
    cache = LRUCache(1)
    cache.put("a", 1)
    cache.put("b", 2)
    assert "a" not in cache
    assert cache.get("b") == 2


@pytest.mark.parametrize("bad", [0, -1])
def test_invalid_capacity(bad):
    with pytest.raises(ValueError):
        LRUCache(bad)


def test_operations_are_constant_time():
    cache = LRUCache(1000)
    start = time.perf_counter()
    for i in range(200_000):
        cache.put(i, i)
        cache.get(i - 500)
    assert time.perf_counter() - start < 3.0
