from dataclasses import dataclass, field

import mlx.core as mx

from app.config import DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE, DEFAULT_TOP_K, DEFAULT_TOP_P

# below this, logits / temperature can overflow float32 and softmax gives NaN
MIN_TEMPERATURE = 1e-5
# below about 1e-38 a top_p is 0 in float32, no token is kept and the pick is random
MIN_TOP_P = 1e-6


@dataclass
class SamplingParams:
    temperature: float = DEFAULT_TEMPERATURE
    top_k: int = DEFAULT_TOP_K
    top_p: float = DEFAULT_TOP_P
    max_tokens: int = DEFAULT_MAX_TOKENS
    stop: list[str] = field(default_factory=list)


def _top5(probs: mx.array) -> tuple[mx.array, mx.array]:
    k = min(5, probs.shape[-1])
    ids = mx.argpartition(-probs, kth=k - 1, axis=-1)[:, :k]
    values = mx.take_along_axis(probs, ids, axis=-1)
    order = mx.argsort(-values, axis=-1)
    return mx.take_along_axis(ids, order, axis=-1), mx.take_along_axis(values, order, axis=-1)


def _filter(probs: mx.array, top_ps: list[float], top_ks: list[int]) -> mx.array:
    """Zeroes the probabilities outside each row's top-k, then outside its top-p nucleus."""
    vocab = probs.shape[-1]
    k = mx.array([x if 0 < x < vocab else vocab for x in top_ks], dtype=mx.int32)[:, None]
    p = mx.array([max(x, MIN_TOP_P) for x in top_ps], dtype=mx.float32)[:, None]
    p_off = mx.array([not 0.0 < x < 1.0 for x in top_ps])[:, None]

    descending = -mx.sort(-probs, axis=-1)
    k_threshold = mx.take_along_axis(descending, k - 1, axis=-1)
    kept = mx.where(descending >= k_threshold, descending, 0.0)
    nucleus_mass = p * mx.sum(kept, axis=-1, keepdims=True)
    in_nucleus = ((mx.cumsum(kept, axis=-1) - kept) < nucleus_mass) | p_off
    p_threshold = mx.min(mx.where(in_nucleus, kept, mx.inf), axis=-1, keepdims=True)
    return mx.where((probs >= k_threshold) & (probs >= p_threshold), probs, 0.0)


def sample_batch(
    logits: mx.array,
    temperatures: list[float],
    top_ps: list[float],
    top_ks: list[int],
    want_top5: bool = False,
) -> tuple[mx.array, tuple[mx.array, mx.array] | None]:
    """Builds one lazy graph that picks a token for every row of `logits` (B, V).

    Rows with temperature below MIN_TEMPERATURE take the argmax. Nothing is evaluated here,
    so the caller reads the whole batch with a single sync. The top-5 (ids, probabilities)
    covers every row, at that row's temperature, and is only built when asked for."""
    logits = logits.astype(mx.float32)
    temperatures = [t if t >= MIN_TEMPERATURE else 0.0 for t in temperatures]
    greedy = mx.argmax(logits, axis=-1)
    sampling = [t > 0.0 for t in temperatures]
    if not want_top5 and not any(sampling):
        return greedy, None

    temps = mx.array(temperatures, dtype=mx.float32)[:, None]
    probs = mx.softmax(logits / mx.where(temps > 0.0, temps, 1.0), axis=-1)
    top5 = _top5(probs) if want_top5 else None
    if not any(sampling):
        return greedy, top5

    if any(
        s and (k > 0 or 0.0 < p < 1.0) for s, k, p in zip(sampling, top_ks, top_ps, strict=True)
    ):
        probs = _filter(probs, top_ps, top_ks)
    sampled = mx.random.categorical(mx.log(probs))
    return mx.where(temps[:, 0] > 0.0, sampled, greedy), top5
