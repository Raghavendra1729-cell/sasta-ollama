import copy
import threading
import time
from collections import OrderedDict
from typing import Any

import mlx.core as mx


class PrefixKVCache:
    """Thread-safe bounded LRU + TTL cache for shared system-prompt KV tensors."""

    def __init__(
        self,
        max_entries: int = 8,
        max_memory_mb: float = 512.0,
        ttl_seconds: float = 300.0,
    ) -> None:
        self.max_entries = max_entries
        self.max_memory_bytes = int(max_memory_mb * 1024 * 1024)
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._store: OrderedDict[tuple[int, ...], tuple[list[Any], float, int]] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def _evict_expired(self, now: float) -> None:
        expired = [k for k, (_, ts, _) in self._store.items() if (now - ts) > self.ttl_seconds]
        for k in expired:
            del self._store[k]
            self.evictions += 1

    def _total_bytes(self) -> int:
        return sum(nbytes for _, _, nbytes in self._store.values())

    @staticmethod
    def _measure_bytes(kv_cache: list[Any]) -> int:
        return sum(int(layer.nbytes) for layer in kv_cache if hasattr(layer, "nbytes"))

    @staticmethod
    def _clone_cache(kv_cache: list[Any]) -> list[Any]:
        # Clone layer containers and arrays so subsequent decoding never mutates cached snapshots.
        cloned = []
        for layer in kv_cache:
            new_layer = copy.copy(layer)
            if hasattr(layer, "keys") and layer.keys is not None:
                new_layer.keys = mx.array(layer.keys)
            if hasattr(layer, "values") and layer.values is not None:
                new_layer.values = mx.array(layer.values)
            cloned.append(new_layer)
        return cloned

    @classmethod
    def _own_copy(cls, kv_cache: list[Any]) -> list[Any]:
        """A clone that owns its memory. A row cut out of a group's cache is only a view, and
        keeping the view would keep the whole group's arrays alive, unseen by the memory limit."""
        owned = cls._clone_cache(kv_cache)
        for layer in owned:
            layer.keys = mx.contiguous(layer.keys)
            layer.values = mx.contiguous(layer.values)
        mx.eval([(layer.keys, layer.values) for layer in owned])
        return owned

    def has(self, prefix_tokens: tuple[int, ...]) -> bool:
        with self._lock:
            self._evict_expired(time.monotonic())
            return prefix_tokens in self._store

    def count_lookups(self, hit: bool, n: int) -> None:
        with self._lock:
            if hit:
                self.hits += n
            else:
                self.misses += n

    def get(self, prefix_tokens: tuple[int, ...], count: bool = True) -> list[Any] | None:
        """A copy of the entry, or None. With count=False the caller reports the lookup
        itself through count_lookups."""
        with self._lock:
            now = time.monotonic()
            self._evict_expired(now)
            if prefix_tokens not in self._store:
                self.misses += count
                return None
            self.hits += count
            kv_cache, _, nbytes = self._store[prefix_tokens]
            self._store[prefix_tokens] = (kv_cache, now, nbytes)
            self._store.move_to_end(prefix_tokens)
            return self._clone_cache(kv_cache)

    def put(self, prefix_tokens: tuple[int, ...], kv_cache: list[Any]) -> None:
        nbytes = self._measure_bytes(kv_cache)
        if nbytes > self.max_memory_bytes:
            return
        snapshot = self._own_copy(kv_cache)
        with self._lock:
            now = time.monotonic()
            self._evict_expired(now)
            if prefix_tokens in self._store:
                self._store.move_to_end(prefix_tokens)
            self._store[prefix_tokens] = (snapshot, now, nbytes)

            while (
                len(self._store) > self.max_entries or self._total_bytes() > self.max_memory_bytes
            ):
                self._store.popitem(last=False)
                self.evictions += 1

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self.hits = 0
            self.misses = 0
            self.evictions = 0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            self._evict_expired(time.monotonic())
            lookups = self.hits + self.misses
            return {
                "entries": len(self._store),
                "max_entries": self.max_entries,
                "memory_bytes": self._total_bytes(),
                "memory_mb": round(self._total_bytes() / (1024 * 1024), 2),
                "max_memory_mb": round(self.max_memory_bytes / (1024 * 1024), 1),
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
                "hit_rate": round(self.hits / lookups, 3) if lookups else 0.0,
            }
