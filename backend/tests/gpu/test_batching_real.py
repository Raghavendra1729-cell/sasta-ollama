import json
import time
from pathlib import Path

import mlx.core as mx
import pytest

from app.config import settings
from app.services.engine import load_engine
from app.services.sampler import SamplingParams
from app.services.scheduler import (
    BatchScheduler,
    GenRequest,
    TokenEvent,
)
from tests.helpers import Sink

pytestmark = pytest.mark.gpu

WAIT_S = 120.0
MAX_TOKENS = 48
# float16 logits near 20 are 0.0156 apart; a flip this close is rounding, not a bug
NEAR_TIE = 0.05
PROMPTS = [
    "Explain what a hash map is in two sentences.",
    "Write a haiku about the ocean.",
    "List three uses of a stack data structure.",
    "What is the difference between a process and a thread?",
    "Name four planets and one fact about each.",
    "Translate 'good morning, how are you?' into French and Spanish.",
    "Give me a one-line Python function that reverses a string.",
    "Why is the sky blue? Keep it short.",
]
SANITY = json.loads((Path(__file__).parent / "sanity_prompts.json").read_text())


@pytest.fixture(scope="module")
def engine():
    mx.set_default_device(mx.gpu)
    return load_engine(settings)


@pytest.fixture
def make_scheduler(engine):
    created = []

    def create(max_batch: int) -> BatchScheduler:
        scheduler = BatchScheduler(engine, max_batch=max_batch, max_queue=64, max_context=4096)
        created.append(scheduler)
        return scheduler

    yield create
    for scheduler in created:
        scheduler.shutdown()


def wait_for_tokens(sink, count):
    deadline = time.monotonic() + WAIT_S
    while len(sink.tokens) < count and not sink.finished.is_set() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert len(sink.tokens) >= count, f"request stopped after {len(sink.tokens)} tokens"


def build(
    engine,
    user_text,
    max_tokens=MAX_TOKENS,
    temperature=0.0,
    system=None,
    use_prefix_cache=True,
    **kwargs,
):
    messages = [{"role": "user", "content": user_text}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    ids = engine.encode_chat(messages)
    sink = Sink(timeout_s=WAIT_S, must_succeed=True)
    request = GenRequest(
        id=user_text[:20],
        prompt_ids=ids,
        params=SamplingParams(temperature=temperature, max_tokens=max_tokens),
        emit=sink,
        prefix_key=engine.prefix_key(messages, ids, use_prefix_cache),
        **kwargs,
    )
    return request, sink


def run_solo(engine, scheduler, user_text, **kwargs):
    request, sink = build(engine, user_text, **kwargs)
    scheduler.submit(request)
    sink.wait()
    return sink


def run_together(engine, scheduler, texts, **kwargs):
    pairs = [build(engine, text, **kwargs) for text in texts]
    for request, _ in pairs:
        scheduler.submit(request)
    for _, sink in pairs:
        sink.wait()
    return [sink for _, sink in pairs]


def assert_batched(*sinks):
    sizes = [e.batch_size for sink in sinks for e in sink.events if isinstance(e, TokenEvent)]
    assert max(sizes) > 1, "no token was decoded together with another request"


def top2(engine, prompt_ids, generated, step):
    """Runner-up token and top-2 logit gap at `step` of a solo greedy run, from one plain
    forward pass."""
    context = prompt_ids + generated[:step]
    cache = engine.cache_factory(engine.model)
    logits = engine.model(mx.array([context], dtype=mx.int32), cache=cache)[0, -1, :]
    logits = logits.astype(mx.float32)
    order = mx.argsort(logits)[-2:]
    best = logits[order]
    mx.eval(order, best)
    return int(order[0].item()), float(best[1] - best[0])


def assert_same_tokens(engine, index, prompt, solo_tokens, batch_tokens, system=None):
    for step, (a, b) in enumerate(zip(solo_tokens, batch_tokens, strict=False)):
        if a != b:
            messages = [{"role": "user", "content": prompt}]
            if system:
                messages.insert(0, {"role": "system", "content": system})
            ids = engine.encode_chat(messages)
            runner_up, gap = top2(engine, ids, solo_tokens, step)
            if b == runner_up and gap <= NEAR_TIE:
                print(f"prompt {index}: near-tie flip at step {step} (gap {gap:.4f})")
                return
            pytest.fail(
                f"prompt {index} ({prompt!r}) first differs at step {step}: "
                f"solo token {a}, batch token {b}, solo runner-up {runner_up}, "
                f"solo top-2 logit gap {gap:.4f}"
            )
    assert len(solo_tokens) == len(batch_tokens), (
        f"prompt {index}: solo made {len(solo_tokens)} tokens, batch made {len(batch_tokens)}"
    )


@pytest.fixture(scope="module")
def solo_runs(engine):
    scheduler = BatchScheduler(engine, max_batch=1, max_queue=64, max_context=4096)
    try:
        return [run_solo(engine, scheduler, text).tokens for text in PROMPTS]
    finally:
        scheduler.shutdown()


def test_solo_and_batch_of_eight_match(engine, make_scheduler, solo_runs):
    sinks = run_together(engine, make_scheduler(8), PROMPTS)
    assert_batched(*sinks)
    for index, (text, solo_tokens, sink) in enumerate(zip(PROMPTS, solo_runs, sinks, strict=True)):
        assert_same_tokens(engine, index, text, solo_tokens, sink.tokens)


def test_join_at_step_twenty(engine, make_scheduler, solo_runs):
    scheduler = make_scheduler(8)
    first, first_sink = build(engine, PROMPTS[0], max_tokens=200)
    scheduler.submit(first)
    wait_for_tokens(first_sink, 20)
    second, second_sink = build(engine, PROMPTS[1])
    scheduler.submit(second)
    second_sink.wait()
    first.cancel.set()
    first_sink.wait()
    assert_batched(second_sink)
    assert_same_tokens(engine, 1, PROMPTS[1], solo_runs[1], second_sink.tokens)
    n = min(MAX_TOKENS, len(first_sink.tokens))
    assert_same_tokens(engine, 0, PROMPTS[0], solo_runs[0][:n], first_sink.tokens[:n])


def test_leave_from_the_middle(engine, make_scheduler, solo_runs):
    scheduler = make_scheduler(8)
    pairs = [
        build(engine, PROMPTS[0]),
        build(engine, PROMPTS[1], max_tokens=5),
        build(engine, PROMPTS[2]),
    ]
    for request, _ in pairs:
        scheduler.submit(request)
    for _, sink in pairs:
        sink.wait()
    assert len(pairs[1][1].tokens) == 5
    assert_batched(*[sink for _, sink in pairs])
    assert_same_tokens(engine, 0, PROMPTS[0], solo_runs[0], pairs[0][1].tokens)
    assert_same_tokens(engine, 1, PROMPTS[1], solo_runs[1][:5], pairs[1][1].tokens)
    assert_same_tokens(engine, 2, PROMPTS[2], solo_runs[2], pairs[2][1].tokens)


def test_cancel_one_row(engine, make_scheduler, solo_runs):
    scheduler = make_scheduler(8)
    pairs = [
        build(engine, PROMPTS[0]),
        build(engine, PROMPTS[1], max_tokens=200),
        build(engine, PROMPTS[2]),
    ]
    for request, _ in pairs:
        scheduler.submit(request)
    victim, victim_sink = pairs[1]
    wait_for_tokens(victim_sink, 8)
    victim.cancel.set()
    for _, sink in pairs:
        sink.wait()
    assert victim_sink.done.finish_reason == "cancelled"
    assert len(victim_sink.tokens) < 200
    assert_batched(*[sink for _, sink in pairs])
    for index in (0, 2):
        assert_same_tokens(engine, index, PROMPTS[index], solo_runs[index], pairs[index][1].tokens)


def test_mixed_sampling_keeps_the_greedy_row_exact(engine, make_scheduler, solo_runs):
    scheduler = make_scheduler(8)
    greedy, greedy_sink = build(engine, PROMPTS[3])
    hot, hot_sink = build(engine, PROMPTS[4], temperature=1.2)
    scheduler.submit(hot)
    scheduler.submit(greedy)
    greedy_sink.wait()
    hot_sink.wait()
    assert_batched(greedy_sink, hot_sink)
    assert_same_tokens(engine, 3, PROMPTS[3], solo_runs[3], greedy_sink.tokens)


def test_prefix_cache_hit_in_a_batch(engine, make_scheduler):
    system = "You are a careful assistant. Answer briefly and plainly. " * 8
    scheduler = make_scheduler(8)
    engine.prefix_cache.clear()
    questions = [PROMPTS[5], PROMPTS[6], PROMPTS[7]]

    first, first_sink = build(engine, questions[0], system=system)
    scheduler.submit(first)
    first_sink.wait()
    assert not first_sink.done.stats["prefix_cache_hit"]

    hits = [build(engine, text, system=system) for text in questions[1:]]
    for request, _ in hits:
        scheduler.submit(request)
    for _, sink in hits:
        sink.wait()
    assert all(sink.done.stats["prefix_cache_hit"] for _, sink in hits)
    assert_batched(*[sink for _, sink in hits])

    reference = make_scheduler(1)
    for (_, sink), text in zip(hits, questions[1:], strict=True):
        alone, alone_sink = build(engine, text, system=system, use_prefix_cache=False)
        reference.submit(alone)
        alone_sink.wait()
        assert_same_tokens(engine, 0, text, alone_sink.tokens, sink.tokens, system=system)


def check_sanity(sinks):
    wrong = [
        (case["prompt"], case["expect"], sink.text)
        for case, sink in zip(SANITY, sinks, strict=True)
        if case["expect"].lower() not in sink.text.lower()
    ]
    assert not wrong, f"answers missing the expected text: {wrong}"


def test_sanity_answers_alone(engine, make_scheduler):
    scheduler = make_scheduler(1)
    check_sanity([run_solo(engine, scheduler, case["prompt"], max_tokens=32) for case in SANITY])


def test_sanity_answers_in_batches_of_eight(engine, make_scheduler):
    scheduler = make_scheduler(8)
    sinks = []
    for start in range(0, len(SANITY), 8):
        texts = [case["prompt"] for case in SANITY[start : start + 8]]
        sinks.extend(run_together(engine, scheduler, texts, max_tokens=32))
    assert_batched(*sinks)
    check_sanity(sinks)


def plain_greedy(engine, prompt_ids, max_tokens):
    """Reference decode with mlx-lm's own single-request KVCache, no batch code involved."""
    cache = engine.cache_factory(engine.model)
    logits = engine.model(mx.array([prompt_ids], dtype=mx.int32), cache=cache)[0, -1, :]
    tokens = []
    for _ in range(max_tokens):
        token = int(mx.argmax(logits).item())
        if token in engine.eos_ids:
            break
        tokens.append(token)
        logits = engine.model(mx.array([[token]], dtype=mx.int32), cache=cache)[0, -1, :]
    return tokens


def test_solo_matches_a_plain_decode_loop(engine, solo_runs):
    for index, (text, solo_tokens) in enumerate(zip(PROMPTS, solo_runs, strict=True)):
        ids = engine.encode_chat([{"role": "user", "content": text}])
        reference = plain_greedy(engine, ids, MAX_TOKENS)
        assert_same_tokens(engine, index, text, reference, solo_tokens)


def test_long_prompt_joining_in_small_chunks_matches_reading_it_alone(engine, make_scheduler):
    text = " ".join(PROMPTS * 8)
    alone = run_solo(engine, make_scheduler(1), text)
    scheduler = make_scheduler(8)
    running, running_sink = build(engine, PROMPTS[0], max_tokens=300)
    scheduler.submit(running)
    wait_for_tokens(running_sink, 5)
    joined = run_solo(engine, scheduler, text)
    running.cancel.set()
    running_sink.wait()
    assert_batched(joined)
    assert joined.done.prompt_tokens > engine.prefill_chunk_size > engine.busy_chunk_size
    assert_same_tokens(engine, 0, text, alone.tokens, joined.tokens)
