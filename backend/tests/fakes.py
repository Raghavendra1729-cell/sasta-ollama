import threading
import time

import mlx.core as mx
from mlx_lm.models.cache import KVCache


class FakeModel:
    """Speaks the Qwen2 cache protocol, with a tiny hidden state per position. In every layer a
    position's key and value come from its hidden state, and the layer output adds a masked sum
    over the keys and values it can see. So layer L+1's cache depends on what each position could
    attend to in layer L: a wrong mask, a wrong position, a wrong cache row or visible padding
    changes the cache and the tokens that follow, in prefill as well as in decode."""

    MOD = 251.0

    def __init__(self, vocab: int = 64, n_layers: int = 2) -> None:
        self.vocab = vocab
        self.n_layers = n_layers
        self.gate: threading.Event | None = None
        self.delay_s = 0.0
        self.fail_decode_calls = 0
        self.fail_on_token: int | None = None
        self.decode_batch_sizes: list[int] = []
        self.prefill_shapes: list[tuple[int, int]] = []

    def __call__(self, inputs: mx.array, cache) -> mx.array:
        if self.gate is not None:
            self.gate.wait(timeout=10)
        if self.delay_s:
            time.sleep(self.delay_s)
        B, N = inputs.shape
        if N == 1 and B >= 1 and not isinstance(cache[0], KVCache):
            self.decode_batch_sizes.append(B)
            if self.fail_decode_calls > 0:
                self.fail_decode_calls -= 1
                raise RuntimeError("simulated decode failure")
        if isinstance(cache[0], KVCache):
            self.prefill_shapes.append((B, N))
        if (
            self.fail_on_token is not None
            and isinstance(cache[0], KVCache)
            and any(self.fail_on_token in row for row in inputs.tolist())
        ):
            raise RuntimeError("simulated prefill failure")

        mask = cache[0].make_mask(N, return_array=True, window_size=None)
        hidden = inputs.astype(mx.float32) + 1
        for layer in cache:
            if isinstance(layer.offset, int):
                position = (layer.offset + mx.arange(N)).reshape(1, N)
            else:
                position = layer.offset[:, None] + mx.arange(N)[None, :]
            position = position.astype(mx.float32)
            key = mx.remainder(hidden * (position + 1), self.MOD)
            value = mx.remainder(hidden + position, 7.0) + 1
            keys, values = layer.update_and_fetch(
                key.reshape(B, 1, N, 1), value.reshape(B, 1, N, 1)
            )
            L = keys.shape[2]
            layer_mask = mx.ones((N, L), dtype=mx.bool_) if mask is None else mask
            layer_mask = mx.broadcast_to(layer_mask, (B, 1, N, L))
            visible = (keys[:, 0, :, 0] + values[:, 0, :, 0] + 1)[:, None, :]
            seen = mx.sum(layer_mask[:, 0].astype(mx.float32) * visible, axis=-1)
            hidden = mx.remainder(hidden + seen, self.MOD)
        next_tokens = hidden.astype(mx.int32) % self.vocab
        return mx.where(mx.arange(self.vocab)[None, None, :] == next_tokens[:, :, None], 50.0, 0.0)


class FakeDetokenizer:
    def __init__(self, tokenizer) -> None:
        self._tokenizer = tokenizer
        self.reset()

    def reset(self) -> None:
        self.last_segment = ""

    def add_token(self, token_id: int) -> None:
        self.last_segment = self._tokenizer.decode([token_id])

    def finalize(self) -> None:
        self.last_segment = ""


class FakeTokenizer:
    def __init__(self, vocab: int = 64, eos_ids: set[int] | None = None) -> None:
        self.vocab = vocab
        self.eos_token_ids = eos_ids or set()

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=False) -> str:
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def encode(self, text: str) -> list[int]:
        return [ord(ch) % self.vocab for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(ord("a") + i % 26) for i in ids)

    @property
    def detokenizer(self) -> FakeDetokenizer:
        return FakeDetokenizer(self)


def make_fake_cache(model: FakeModel) -> list[KVCache]:
    return [KVCache() for _ in range(model.n_layers)]
