# LRU cache

Create `lru_cache.py` in /workspace containing a class `LRUCache`:

- `LRUCache(capacity)`: `capacity` is the maximum number of entries. Raise `ValueError` if it is less than 1.
- `get(key, default=None)`: return the value stored for `key`, or `default` if the key is missing. A successful `get` makes that key the most recently used.
- `put(key, value)`: insert or update `key`. Updating an existing key also makes it the most recently used. If inserting a new key would exceed the capacity, first evict the least recently used entry.
- `len(cache)` returns the number of entries, and `key in cache` says whether a key is present **without** changing its recency.
- `get` and `put` must run in O(1) average time. Do not use `functools.lru_cache`.

The tests are in `tests/`.
