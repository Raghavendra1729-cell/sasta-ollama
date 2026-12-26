import time
from collections.abc import Callable
from dataclasses import dataclass

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from app.config import Settings
from app.services.batch import Batch
from app.services.prefix_cache import PrefixKVCache

# MLX keeps freed arrays for reuse, by default up to most of the Mac's memory. Every join and
# prefill chunk makes arrays of a new size, so the old ones pile up unused and the Mac swaps.
BUFFER_POOL_BYTES = 1024 * 1024 * 1024


@dataclass
class Prefill:
    """One prompt on its way into the batch. The engine fills it in; `pos` is how many prompt
    tokens the cache already holds."""

    prompt_ids: list[int]
    prefix_key: tuple[int, ...] | None
    cache: list | None = None
    pos: int = 0
    cached_tokens: int = 0
    prefix_hit: bool = False


class Engine:
    def __init__(
        self,
        model,
        tokenizer,
        prefix_cache: PrefixKVCache,
        prefill_chunk_size: int,
        busy_chunk_size: int | None = None,
        cache_factory: Callable = make_prompt_cache,
        load_time_s: float = 0.0,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.prefix_cache = prefix_cache
        self.prefill_chunk_size = prefill_chunk_size
        self.busy_chunk_size = busy_chunk_size or prefill_chunk_size
        self.cache_factory = cache_factory
        self.load_time_s = load_time_s

        self.eos_ids: set[int] = set()
        if getattr(tokenizer, "eos_token_ids", None):
            self.eos_ids.update(tokenizer.eos_token_ids)
        elif getattr(tokenizer, "eos_token_id", None) is not None:
            self.eos_ids.add(int(tokenizer.eos_token_id))

    def new_batch(self) -> Batch:
        return Batch(len(self.cache_factory(self.model)))

    def encode_chat(self, messages: list[dict[str, str]]) -> list[int]:
        text = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        return self.tokenizer.encode(text)

    def prefix_key(
        self, messages: list[dict[str, str]], ids: list[int], use_prefix_cache: bool
    ) -> tuple[int, ...] | None:
        """The one rule for the prefix cache: the system message's tokens, if the caller wants
        the cache and those tokens are exactly the start of the prompt with more after them.
        None means this prompt neither looks up nor stores a prefix."""
        if not use_prefix_cache or not messages or messages[0].get("role") != "system":
            return None
        system_text = self.tokenizer.apply_chat_template(
            [messages[0]], add_generation_prompt=False, tokenize=False
        )
        system_ids = self.tokenizer.encode(system_text)
        if 0 < len(system_ids) < len(ids) and ids[: len(system_ids)] == system_ids:
            return tuple(system_ids)
        return None

    def cached_prefix(self, key: tuple[int, ...] | None) -> tuple[int, ...] | None:
        """The key if the prefix cache holds it right now, else None."""
        return key if key is not None and self.prefix_cache.has(key) else None

    def tokens_to_prefill(self, prompt_ids: list[int], key: tuple[int, ...] | None) -> int:
        cached = len(self.cached_prefix(key) or ())
        return len(prompt_ids) - 1 - cached

    def start_prefill(self, prefill: Prefill) -> None:
        cached = self.prefix_cache.get(prefill.prefix_key) if prefill.prefix_key else None
        if cached is None:
            prefill.cache = self.cache_factory(self.model)
            return
        prefill.cache = cached
        prefill.pos = prefill.cached_tokens = len(prefill.prefix_key)
        prefill.prefix_hit = True

    def prefill_step(self, prefill: Prefill, budget: int) -> bool:
        """Runs the next `budget` tokens of one prompt. The last prompt token is left for the
        first decode step. Returns True when nothing is left to prefill."""
        ids = prefill.prompt_ids
        stop = len(ids) - 1
        prefix_len = len(prefill.prefix_key or ())
        if prefill.pos < stop:
            start = prefill.pos
            end = min(start + budget, stop)
            if start < prefix_len:
                end = min(end, prefix_len)
            self.model(mx.array([ids[start:end]], dtype=mx.int32), cache=prefill.cache)
            mx.eval([c.state for c in prefill.cache])
            prefill.pos = end
            if prefill.prefix_key and not prefill.prefix_hit and end == prefix_len:
                self.prefix_cache.put(prefill.prefix_key, prefill.cache)
        return prefill.pos >= stop

    def prefill_group(self, group: list[Prefill], budget: int) -> bool:
        """Prefills prompts that share one cache situation (all miss or all hit the same
        prefix) in a single forward pass. Each row's remaining tokens are right-padded to the
        longest; padding at the end is never seen by real tokens under the causal mask.
        Afterwards each prefill gets its own cache holding only its real columns.
        Returns False, without running anything, if the group no longer fits `budget` positions
        because its cached prefix went away after it was formed."""
        key = group[0].prefix_key
        cached = self.prefix_cache.get(key, count=False) if key is not None else None
        prefix = key if cached is not None else None
        start = len(prefix or ())
        ends = [len(p.prompt_ids) - 1 for p in group]
        width = max(end - start for end in ends)
        if len(group) * width > budget:
            return False
        looked_up = sum(p.prefix_key is not None for p in group)
        self.prefix_cache.count_lookups(cached is not None, looked_up)
        for p, end in zip(group, ends, strict=True):
            p.cached_tokens = start
            p.prefix_hit = prefix is not None
            p.pos = end
        rows = [p.prompt_ids[start : p.pos] for p in group]

        cache = self.cache_factory(self.model)
        if cached is not None:
            for layer, cached_layer in zip(cache, cached, strict=True):
                keys = cached_layer.keys[..., :start, :]
                values = cached_layer.values[..., :start, :]
                layer.keys = mx.repeat(keys, len(group), axis=0)
                layer.values = mx.repeat(values, len(group), axis=0)
                layer.offset = start
        if width > 0:
            padded = [row + [0] * (width - len(row)) for row in rows]
            self.model(mx.array(padded, dtype=mx.int32), cache=cache)
        mx.eval([c.state for c in cache])

        stored: set[tuple[int, ...]] = set()
        for index, p in enumerate(group):
            p.cache = self._row_cache(cache, index, p.pos)
            if p.prefix_key and prefix is None and p.prefix_key not in stored:
                stored.add(p.prefix_key)
                self.prefix_cache.put(
                    p.prefix_key, self._row_cache(cache, index, len(p.prefix_key))
                )
        return True

    def _row_cache(self, cache: list, row: int, length: int) -> list:
        out = self.cache_factory(self.model)
        for layer, source in zip(out, cache, strict=True):
            layer.keys = source.keys[row : row + 1, :, :length, :]
            layer.values = source.values[row : row + 1, :, :length, :]
            layer.offset = length
        return out

    def decode_step(self, batch: Batch, tokens: mx.array) -> mx.array:
        logits = self.model(tokens[:, None], cache=batch.layers)
        return logits[:, -1, :]


def load_engine(config: Settings) -> Engine:
    started = time.perf_counter()
    mx.set_cache_limit(BUFFER_POOL_BYTES)
    model, tokenizer = load(config.model_id)
    prefix_cache = PrefixKVCache(
        max_entries=config.prefix_cache_max_entries,
        max_memory_mb=config.prefix_cache_max_mb,
        ttl_seconds=config.prefix_cache_ttl_s,
    )
    return Engine(
        model,
        tokenizer,
        prefix_cache,
        config.prefill_chunk_size,
        config.prefill_chunk_busy,
        load_time_s=round(time.perf_counter() - started, 2),
    )
