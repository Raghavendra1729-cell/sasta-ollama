import mlx.core as mx

STEP = 256


def _left_pad(array: mx.array, columns: int) -> mx.array:
    B, heads, _, dim = array.shape
    return mx.concatenate([mx.zeros((B, heads, columns, dim), array.dtype), array], axis=2)


def _with_spare_columns(array: mx.array) -> mx.array:
    """Appends zero columns up to the next multiple of STEP, always at least one spare."""
    B, heads, length, dim = array.shape
    spare = (length // STEP + 1) * STEP - length
    return mx.concatenate([array, mx.zeros((B, heads, spare, dim), array.dtype)], axis=2)


class BatchLayerCache:
    """One layer of the running batch, shaped like mlx-lm's KVCache so the model can use it.

    Rows are left-padded so every row's newest token sits in the same column.
    """

    def __init__(self) -> None:
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.length = 0
        self.left_pad: list[int] = []
        self._offset: mx.array | None = None

    @property
    def offset(self) -> mx.array:
        if self._offset is None:
            self._offset = mx.array([self.length - pad for pad in self.left_pad], dtype=mx.int32)
        return self._offset

    def real_columns(self) -> tuple[mx.array, mx.array]:
        return self.keys[..., : self.length, :], self.values[..., : self.length, :]

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        if not self.left_pad:
            raise RuntimeError("the batch has no rows; add a row before decoding")
        new_columns = keys.shape[2]
        end = self.length + new_columns
        if end > self.keys.shape[2]:
            B, heads, _, key_dim = keys.shape
            value_dim = values.shape[3]
            grow = ((new_columns + STEP - 1) // STEP) * STEP
            new_keys = mx.zeros((B, heads, grow, key_dim), keys.dtype)
            new_values = mx.zeros((B, heads, grow, value_dim), values.dtype)
            self.keys = mx.concatenate([self.keys[..., : self.length, :], new_keys], axis=2)
            self.values = mx.concatenate([self.values[..., : self.length, :], new_values], axis=2)
        self.keys[..., self.length : end, :] = keys
        self.values[..., self.length : end, :] = values
        self.length = end
        self._offset = None
        return self.keys[..., :end, :], self.values[..., :end, :]

    def make_mask(self, N: int, return_array: bool = False, window_size: int | None = None):
        if window_size is not None:
            raise NotImplementedError("sliding-window attention is not supported here")
        if N != 1:
            raise ValueError("a batch layer cache only supports decoding one token per row")
        # update_and_fetch appends the new column before attention, so the mask is one wider
        columns = mx.arange(self.length + 1)
        first_real = mx.array(self.left_pad, dtype=mx.int32)
        return (columns[None, :] >= first_real[:, None])[:, None, None, :]

    def merged_with_row(self, keys: mx.array, values: mx.array):
        """Returns (keys, values, length, left_pad) with one more row; does not change self."""
        row_length = keys.shape[2]
        if self.keys is None:
            length, left_pad = row_length, [0]
            all_keys, all_values = keys, values
        else:
            current_keys, current_values = self.real_columns()
            left_pad = list(self.left_pad)
            length = self.length
            if row_length < length:
                row_pad = length - row_length
                keys, values = _left_pad(keys, row_pad), _left_pad(values, row_pad)
            else:
                row_pad = 0
                extra = row_length - length
                current_keys, current_values = (
                    _left_pad(current_keys, extra),
                    _left_pad(current_values, extra),
                )
                left_pad = [pad + extra for pad in left_pad]
                length = row_length
            left_pad.append(row_pad)
            all_keys = mx.concatenate([current_keys, keys], axis=0)
            all_values = mx.concatenate([current_values, values], axis=0)
        return _with_spare_columns(all_keys), _with_spare_columns(all_values), length, left_pad

    def kept_rows(self, indices: list[int]):
        """Returns (keys, values, length, left_pad) with only these rows; does not change self."""
        rows = mx.array(indices, dtype=mx.int32)
        left_pad = [self.left_pad[i] for i in indices]
        trim = min(left_pad)
        keys = self.keys[rows][..., trim : self.length, :]
        values = self.values[rows][..., trim : self.length, :]
        return (
            _with_spare_columns(keys),
            _with_spare_columns(values),
            self.length - trim,
            [pad - trim for pad in left_pad],
        )

    def set_state(self, keys, values, length: int, left_pad: list[int]) -> None:
        self.keys, self.values, self.length, self.left_pad = keys, values, length, left_pad
        self._offset = None


class Batch:
    def __init__(self, n_layers: int) -> None:
        self.layers = [BatchLayerCache() for _ in range(n_layers)]

    @property
    def size(self) -> int:
        return len(self.layers[0].left_pad)

    def add_row(self, single_cache: list) -> None:
        merged = []
        for layer, single in zip(self.layers, single_cache, strict=True):
            keys = single.keys[..., : single.offset, :]
            values = single.values[..., : single.offset, :]
            merged.append(layer.merged_with_row(keys, values))
        self._commit(merged)

    def keep_rows(self, indices: list[int]) -> None:
        if any(not 0 <= index < self.size for index in indices):
            raise IndexError(f"row index out of range for a batch of {self.size}")
        if not indices:
            self.reset()
            return
        self._commit([layer.kept_rows(indices) for layer in self.layers])

    def _commit(self, states: list) -> None:
        for layer, state in zip(self.layers, states, strict=True):
            layer.set_state(*state)

    def reset(self) -> None:
        for layer in self.layers:
            layer.set_state(None, None, 0, [])
