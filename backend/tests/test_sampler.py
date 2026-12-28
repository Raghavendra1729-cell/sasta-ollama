from unittest.mock import patch

import mlx.core as mx

from app.schemas.chat import ChatRequest
from app.services import sampler
from app.services.sampler import SamplingParams, sample_batch


def pick(logits, temperature, top_k=0, top_p=1.0, want_top5=False):
    rows = logits if logits.ndim == 2 else logits[None, :]
    count = rows.shape[0]
    tokens, top5 = sample_batch(
        rows, [temperature] * count, [top_p] * count, [top_k] * count, want_top5
    )
    return tokens.tolist(), top5


def spy_on_categorical():
    seen = []
    real = mx.random.categorical

    def spy(scores, *args, **kwargs):
        seen.append(scores.tolist())
        return real(scores, *args, **kwargs)

    return seen, patch("mlx.core.random.categorical", spy)


def test_greedy_returns_argmax_and_sorted_top5_probabilities():
    logits = mx.array([[0.1, 2.5, 5.0, -1.0, 1.0, 3.0]], dtype=mx.float32)
    tokens, top5 = pick(logits, 0.0, want_top5=True)
    ids, values = top5[0].tolist()[0], top5[1].tolist()[0]
    assert tokens == [2]
    assert ids[:2] == [2, 5]
    assert len(ids) == 5
    assert values == sorted(values, reverse=True)
    assert sum(values) <= 1.01


def test_higher_temperature_flattens_probability_distribution():
    logits = mx.array([[3.0, 2.0, 1.0, 0.5, 0.0, -1.0]], dtype=mx.float32)
    _, cool = pick(logits, 0.3, want_top5=True)
    _, hot = pick(logits, 1.5, want_top5=True)
    assert cool[1].tolist()[0][0] > hot[1].tolist()[0][0]


def test_top_k_restricts_support_to_top_k_tokens():
    logits = mx.array([1.0, 0.9, 0.8, 0.8, 0.8, 0.8], dtype=mx.float32)
    picks = {pick(logits, 1.0, top_k=2)[0][0] for _ in range(100)}
    assert picks == {0, 1}


def test_top5_is_skipped_unless_requested():
    logits = mx.array([[0.1, 2.5, 5.0]], dtype=mx.float32)
    for temperature in (0.0, 0.8):
        assert pick(logits, temperature)[1] is None


def test_top_p_restricts_support_to_nucleus():
    logits = mx.array([2.0, 1.9, 0.0, 0.0, 0.0, 0.0], dtype=mx.float32)
    picks = {pick(logits, 1.0, top_p=0.5)[0][0] for _ in range(100)}
    assert picks == {0, 1}


def test_filtered_tokens_get_minus_infinity_not_a_small_chance():
    logits = mx.array([3.0, 2.0, 1.0, 0.0, -1.0, -2.0], dtype=mx.float32)
    for kwargs, kept in (({"top_k": 2}, 2), ({"top_p": 0.5}, 1)):
        seen, patched = spy_on_categorical()
        with patched:
            pick(logits, 1.0, **kwargs)
        finite = [v for v in seen[0][0] if v > float("-inf")]
        assert len(finite) == kept
        assert seen[0][0].count(float("-inf")) == 6 - kept


def test_top_p_compares_against_the_mass_kept_by_top_k():
    logits = -0.001 * mx.arange(100, dtype=mx.float32)
    seen, patched = spy_on_categorical()
    with patched:
        pick(logits, 1.0, top_k=4, top_p=0.6)
    assert len([v for v in seen[0][0] if v > float("-inf")]) == 3


def test_each_row_uses_its_own_parameters():
    logits = mx.array(
        [
            [5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
            [5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
            [5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
            [5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
        ]
    )
    temperatures = [0.0, 1.0, 1.0, 1.0]
    top_ps = [1.0, 1.0, 1e-6, 1.0]
    top_ks = [0, 1, 0, 3]
    for _ in range(20):
        tokens, _ = sample_batch(logits, temperatures, top_ps, top_ks)
        tokens = tokens.tolist()
        assert tokens[0] == 0
        assert tokens[1] == 0
        assert tokens[2] == 0
        assert tokens[3] in (0, 1, 2)


def test_batched_support_matches_the_single_row_support():
    logits = mx.random.normal((6, 50))
    settings = [
        (0.8, 0.9, 0),
        (1.0, 0.5, 5),
        (0.5, 1.0, 3),
        (1.3, 0.3, 0),
        (1.0, 1.0, 0),
        (0.7, 0.8, 10),
    ]
    seen, patched = spy_on_categorical()
    with patched:
        sample_batch(
            logits, [s[0] for s in settings], [s[1] for s in settings], [s[2] for s in settings]
        )
    batched = seen[0]
    for row, (temperature, top_p, top_k) in enumerate(settings):
        seen.clear()
        with patched:
            pick(logits[row], temperature, top_k=top_k, top_p=top_p)
        single_support = [v > float("-inf") for v in seen[0][0]]
        assert [v > float("-inf") for v in batched[row]] == single_support


def test_a_greedy_row_ignores_the_sampled_rows_around_it():
    logits = mx.random.normal((3, 40))
    expected = mx.argmax(logits[1]).item()
    for _ in range(10):
        tokens, _ = sample_batch(logits, [1.0, 0.0, 0.7], [0.9, 0.9, 0.9], [0, 0, 40])
        assert tokens.tolist()[1] == expected


def test_all_greedy_batch_does_not_sort():
    logits = mx.random.normal((3, 40))
    with patch.object(sampler.mx, "sort", side_effect=AssertionError("sorted")):
        tokens, _ = sample_batch(logits, [0.0] * 3, [0.9] * 3, [40] * 3)
    assert tokens.tolist() == mx.argmax(logits, axis=-1).tolist()


def test_top5_uses_each_rows_own_temperature():
    logits = mx.array([[3.0, 2.0, 1.0, 0.5, 0.0, -1.0]] * 2)
    _, top5 = sample_batch(logits, [0.3, 1.5], [1.0, 1.0], [0, 0], want_top5=True)
    values = top5[1].tolist()
    assert values[0][0] > values[1][0]


def test_defaults_are_defined_once():
    params = SamplingParams()
    request = ChatRequest(messages=[{"role": "user", "content": "hi"}])
    assert (params.temperature, params.top_k, params.top_p, params.max_tokens) == (
        request.temperature,
        request.top_k,
        request.top_p,
        request.token_limit,
    )


def test_tiny_positive_temperature_is_greedy_and_never_nan():
    logits = mx.array([[1.0, 5.0, 2.0, -3.0], [4.0, 0.5, 9.0, 1.0]])
    tokens, top5 = sample_batch(logits, [1e-40, 1e-30], [1.0, 1.0], [0, 0], want_top5=True)
    assert tokens.tolist() == [1, 2]
    assert not mx.any(mx.isnan(top5[1])).item()


def test_a_top_p_too_small_for_float32_still_picks_the_top_token():
    logits = mx.array([[1.0, 2.0, 3.0, 0.0]])
    picks = {sample_batch(logits, [1.0], [1e-50], [0])[0].item() for _ in range(20)}
    assert picks == {2}
