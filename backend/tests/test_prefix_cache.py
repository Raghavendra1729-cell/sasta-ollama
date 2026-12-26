import threading
from unittest.mock import patch

import mlx.core as mx

from app.services.prefix_cache import PrefixKVCache


class _FakeLayer:
    def __init__(self, values: list[float]) -> None:
        self.keys = mx.array(values, dtype=mx.float32)
        self.values = mx.array(values, dtype=mx.float32)
        self.offset = len(values)

    @property
    def nbytes(self) -> int:
        return int(self.keys.nbytes + self.values.nbytes)


def test_lru_eviction_ttl_expiry_and_clone_isolation():
    fake_now = [100.0]
    with patch("app.services.prefix_cache.time.monotonic", side_effect=lambda: fake_now[0]):
        cache = PrefixKVCache(max_entries=2, max_memory_mb=10.0, ttl_seconds=60.0)
        cache.put((1, 2), [_FakeLayer([1.0, 2.0, 3.0])])
        cache.put((3, 4), [_FakeLayer([4.0, 5.0, 6.0])])

        hit = cache.get((1, 2))
        assert hit is not None
        hit[0].offset = 999
        hit[0].keys = mx.array([99.0, 99.0, 99.0], dtype=mx.float32)

        refetched = cache.get((1, 2))
        assert refetched[0].offset == 3
        assert refetched[0].keys.tolist() == [1.0, 2.0, 3.0]

        cache.put((5, 6), [_FakeLayer([7.0, 8.0, 9.0])])
        assert cache.get((3, 4)) is None
        assert cache.get((1, 2)) is not None

        fake_now[0] += 61.0
        assert cache.get((1, 2)) is None
        assert cache.stats()["evictions"] >= 2


def test_memory_cap_evicts_oldest_and_skips_oversized_entry():
    cache = PrefixKVCache(max_entries=10, max_memory_mb=0.003, ttl_seconds=60.0)
    cache.put((1,), [_FakeLayer([1.0] * 256)])
    cache.put((2,), [_FakeLayer([2.0] * 256)])
    assert cache.stats()["entries"] == 1
    assert cache.get((1,)) is None
    assert cache.get((2,)) is not None

    cache.put((3,), [_FakeLayer([3.0] * 1024)])
    assert cache.get((3,)) is None


def test_concurrent_reads_writes_and_clear_are_thread_safe():
    cache = PrefixKVCache(max_entries=4, max_memory_mb=16.0, ttl_seconds=60.0)
    errors: list[Exception] = []

    def worker(idx: int):
        try:
            for step in range(30):
                key = (idx, step % 5)
                cache.put(key, [_FakeLayer([float(idx), float(step)])])
                cache.get(key)
                cache.stats()
                if step == 15:
                    cache.clear()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []


def test_a_row_cut_from_a_group_does_not_keep_the_whole_group_in_memory():
    before = mx.get_active_memory()
    cache = PrefixKVCache(max_entries=4, max_memory_mb=16.0, ttl_seconds=60.0)
    group = _FakeLayer([0.0])
    group.keys = mx.zeros((8, 2, 256, 128)) + 1
    group.values = mx.zeros((8, 2, 256, 128)) + 1
    mx.eval(group.keys, group.values)
    row = _FakeLayer([0.0])
    row.keys = group.keys[1:2, :, :30, :]
    row.values = group.values[1:2, :, :30, :]
    cache.put((1,), [row])
    del group, row

    held = mx.get_active_memory() - before
    assert held <= cache.stats()["memory_bytes"] + 64 * 1024
    assert cache.get((1,))[0].keys.shape == (1, 2, 30, 128)
