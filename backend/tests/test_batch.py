import mlx.core as mx
import pytest
from mlx_lm.models.cache import KVCache

from app.services.batch import STEP, Batch, BatchLayerCache

HEADS, DIM, LAYERS = 2, 4, 2


def single_cache(length: int, seed: int) -> list[KVCache]:
    caches = []
    for layer in range(LAYERS):
        cache = KVCache()
        base = float(seed * 1000 + layer * 100)
        data = base + mx.arange(HEADS * length * DIM, dtype=mx.float32).reshape(
            1, HEADS, length, DIM
        )
        cache.update_and_fetch(data, -data)
        caches.append(cache)
    return caches


def row_data(batch: Batch, layer: int, row: int):
    cache = batch.layers[layer]
    start = cache.left_pad[row]
    return cache.keys[row, :, start : cache.length, :], cache.values[
        row, :, start : cache.length, :
    ]


def build(lengths: list[int]):
    singles = [single_cache(n, seed=i + 1) for i, n in enumerate(lengths)]
    batch = Batch(LAYERS)
    for single in singles:
        batch.add_row(single)
    return batch, singles


def assert_rows_match(batch: Batch, singles: list, order: list[int]):
    for row, source in enumerate(order):
        for layer in range(LAYERS):
            keys, values = row_data(batch, layer, row)
            real = singles[source][layer]
            assert mx.array_equal(keys, real.keys[0, :, : real.offset, :])
            assert mx.array_equal(values, real.values[0, :, : real.offset, :])


def test_add_rows_shapes_padding_and_offsets():
    batch, singles = build([3, 7, 5])
    assert batch.size == 3
    assert batch.layers[0].length == 7
    for layer in batch.layers:
        assert layer.left_pad == [4, 0, 2]
        assert layer.keys.shape[0] == 3 and layer.keys.shape[3] == DIM
        assert layer.offset.tolist() == [3, 7, 5]
        assert layer.offset.dtype == mx.int32
        assert mx.array_equal(layer.keys[0, :, :4, :], mx.zeros((HEADS, 4, DIM)))
        assert mx.array_equal(layer.keys[2, :, :2, :], mx.zeros((HEADS, 2, DIM)))
    assert_rows_match(batch, singles, [0, 1, 2])


def test_each_added_row_grows_the_batch_by_one():
    batch = Batch(LAYERS)
    for expected, length in enumerate((3, 7, 5), start=1):
        batch.add_row(single_cache(length, expected))
        assert batch.size == expected


def test_decode_mask_covers_the_column_about_to_be_written():
    batch, _ = build([3, 7, 5])
    layer = batch.layers[0]
    mask = layer.make_mask(1)
    assert mask.shape == (3, 1, 1, 8)
    assert mask.dtype == mx.bool_
    expected = [[False] * 4 + [True] * 4, [True] * 8, [False] * 2 + [True] * 6]
    assert mask[:, 0, 0, :].tolist() == expected


def test_mask_rejects_multi_token_input():
    batch, _ = build([3])
    with pytest.raises(ValueError):
        batch.layers[0].make_mask(2)


def test_update_and_fetch_appends_a_column_and_moves_offsets():
    batch, singles = build([3, 7, 5])
    layer = batch.layers[0]
    new = mx.full((3, HEADS, 1, DIM), 9.0)
    keys, values = layer.update_and_fetch(new, -new)
    assert keys.shape == (3, HEADS, 8, DIM) and values.shape == keys.shape
    assert layer.length == 8
    assert layer.offset.tolist() == [4, 8, 6]
    assert mx.array_equal(keys[:, :, 7:, :], new)
    assert layer.make_mask(1).shape == (3, 1, 1, 9)
    assert mx.array_equal(keys[1, :, :7, :], singles[1][0].keys[0, :, :7, :])


def test_cache_grows_in_steps_and_keeps_data():
    batch, singles = build([3, 7])
    layer = batch.layers[0]
    for step in range(600):
        column = mx.full((2, HEADS, 1, DIM), float(step))
        keys, _ = layer.update_and_fetch(column, column)
    assert layer.length == 607
    assert keys.shape[2] == 607
    assert mx.array_equal(keys[1, :, :7, :], singles[1][0].keys[0, :, :7, :])
    assert mx.array_equal(keys[0, :, 4:7, :], singles[0][0].keys[0, :, :3, :])
    assert mx.array_equal(keys[1, :, 606, :], mx.full((HEADS, DIM), 599.0))


def test_keep_rows_drops_a_middle_row_and_keeps_the_others():
    batch, singles = build([7, 3, 5])
    batch.keep_rows([0, 2])
    assert batch.size == 2 and batch.layers[0].length == 7
    assert batch.layers[0].left_pad == [0, 2]
    assert_rows_match(batch, singles, [0, 2])


def test_keep_rows_trims_shared_padding_when_the_longest_row_goes():
    batch, singles = build([3, 7, 5])
    batch.keep_rows([0, 2])
    assert batch.size == 2 and batch.layers[0].length == 5
    for layer in batch.layers:
        assert layer.left_pad == [2, 0]
        assert layer.offset.tolist() == [3, 5]
    assert_rows_match(batch, singles, [0, 2])


def test_keep_rows_drops_several_rows_in_one_call():
    batch, singles = build([3, 9, 5, 7])
    batch.keep_rows([2])
    assert batch.size == 1 and batch.layers[0].length == 5
    assert batch.layers[0].left_pad == [0]
    assert_rows_match(batch, singles, [2])


def test_keep_nothing_resets_and_batch_is_reusable():
    batch, _ = build([3, 7])
    batch.keep_rows([])
    assert batch.size == 0 and batch.layers[0].length == 0
    assert all(layer.keys is None for layer in batch.layers)
    fresh = single_cache(4, 9)
    batch.add_row(fresh)
    assert batch.layers[0].length == 4 and batch.layers[0].left_pad == [0]
    assert_rows_match(batch, [fresh], [0])


@pytest.mark.parametrize("bad", [[3], [-1], [0, 5]])
def test_keep_rows_validates_indices_and_changes_nothing(bad):
    batch, singles = build([3, 7, 5])
    with pytest.raises(IndexError):
        batch.keep_rows(bad)
    assert batch.size == 3 and batch.layers[0].length == 7
    assert_rows_match(batch, singles, [0, 1, 2])


def test_failed_add_row_leaves_batch_unchanged():
    batch, singles = build([3, 7])
    broken = single_cache(5, 3)
    broken[1].keys = mx.zeros((1, HEADS + 1, 5, DIM))
    with pytest.raises(ValueError):
        batch.add_row(broken)
    assert batch.size == 2 and batch.layers[0].length == 7
    assert_rows_match(batch, singles, [0, 1])


def test_add_row_leaves_room_so_the_next_step_does_not_reallocate():
    batch, _ = build([3, 7, 5])
    layer = batch.layers[0]
    capacity = layer.keys.shape[2]
    assert 0 < capacity - layer.length <= STEP
    assert layer.values.shape[2] == capacity
    column = mx.full((3, HEADS, 1, DIM), 1.0)
    layer.update_and_fetch(column, column)
    assert layer.keys.shape[2] == capacity


def test_keep_rows_does_not_carry_more_than_one_step_of_spare_columns():
    batch, _ = build([3, 7, 5])
    column = mx.full((3, HEADS, 1, DIM), 1.0)
    for layer in batch.layers:
        for _ in range(2 * STEP):
            layer.update_and_fetch(column, column)
    assert batch.layers[0].keys.shape[2] >= 2 * STEP
    batch.keep_rows([1])
    for layer in batch.layers:
        assert 0 < layer.keys.shape[2] - layer.length <= STEP


def test_sliding_window_masks_are_refused():
    batch, _ = build([3])
    with pytest.raises(NotImplementedError):
        batch.layers[0].make_mask(1, window_size=128)


def test_update_and_fetch_refuses_an_empty_cache():
    layer = BatchLayerCache()
    column = mx.zeros((1, HEADS, 1, DIM))
    with pytest.raises(RuntimeError):
        layer.update_and_fetch(column, column)
    assert layer.left_pad == [] and layer.length == 0


def test_joining_and_leaving_rows_do_not_evaluate(monkeypatch):
    batch = Batch(1)
    cache = KVCache()
    cache.update_and_fetch(mx.ones((1, 2, 3, 4)), mx.ones((1, 2, 3, 4)))

    def refuse(*args):
        raise AssertionError("mx.eval called")

    monkeypatch.setattr(mx, "eval", refuse)
    batch.add_row([cache])
    batch.add_row([cache])
    batch.keep_rows([1])
    assert batch.size == 1
