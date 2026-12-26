import threading
import time
from itertools import pairwise

import mlx.core as mx
import pytest

from app.config import Settings
from app.services import engine as engine_module
from app.services import scheduler as scheduler_module
from app.services.engine import Engine, Prefill
from app.services.prefix_cache import PrefixKVCache
from app.services.sampler import SamplingParams
from app.services.scheduler import (
    BatchScheduler,
    ContextTooLongError,
    DoneEvent,
    ErrorEvent,
    GenRequest,
    PromptTooShortError,
    QueueFullError,
    SchedulerShutDownError,
    TokenEvent,
)
from tests.fakes import FakeDetokenizer, FakeModel, FakeTokenizer, make_fake_cache
from tests.helpers import Sink

WAIT_S = 10.0


def make_engine(model=None, chunk=512, eos=None, busy_chunk=None) -> Engine:
    model = model or FakeModel()
    prefix_cache = PrefixKVCache(max_entries=4, max_memory_mb=16, ttl_seconds=60)
    return Engine(
        model,
        FakeTokenizer(model.vocab, eos),
        prefix_cache,
        chunk,
        busy_chunk,
        cache_factory=make_fake_cache,
    )


def make_scheduler(engine=None, max_batch=4, max_queue=8, max_context=4096) -> BatchScheduler:
    return BatchScheduler(
        engine or make_engine(),
        max_batch=max_batch,
        max_queue=max_queue,
        max_context=max_context,
    )


def prompt(text: str) -> list[int]:
    return FakeTokenizer().encode(text)


def request(text="hello", max_tokens=20, temperature=0.0, stop=None, **kwargs):
    sink = Sink()
    params = SamplingParams(temperature=temperature, max_tokens=max_tokens, stop=stop or [])
    ids = kwargs.pop("ids", None) or prompt(text)
    prefix_len = kwargs.pop("prefix_len", 0)
    if prefix_len:
        kwargs["prefix_key"] = tuple(ids[:prefix_len])
    return GenRequest(id=text, prompt_ids=ids, params=params, emit=sink, **kwargs), sink


def solo(text: str, max_tokens=20, **kwargs) -> list[int]:
    scheduler = make_scheduler(max_batch=1)
    try:
        req, sink = request(text, max_tokens, **kwargs)
        scheduler.submit(req)
        sink.wait()
        assert isinstance(sink.done, DoneEvent)
        return sink.tokens
    finally:
        scheduler.shutdown()


def wait_until(condition, what="condition") -> None:
    deadline = time.monotonic() + WAIT_S
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.002)
    raise AssertionError(f"timed out waiting for {what}")


PROMPTS = ["ab", "hello world", "the quick brown fox", "x" * 30]


@pytest.fixture
def scheduler_factory():
    created = []

    def create(**kwargs):
        scheduler = make_scheduler(**kwargs)
        created.append(scheduler)
        return scheduler

    yield create
    for scheduler in created:
        scheduler.shutdown()


def test_same_tokens_alone_and_in_batch(scheduler_factory):
    expected = [solo(text, 25) for text in PROMPTS]
    assert len({tuple(t) for t in expected}) > 1

    model = FakeModel()
    model.gate = threading.Event()
    scheduler = scheduler_factory(engine=make_engine(model), max_batch=4)
    sinks = []
    for text in PROMPTS:
        req, sink = request(text, 25)
        scheduler.submit(req)
        sinks.append(sink)
    model.gate.set()
    for sink in sinks:
        sink.wait()
    assert [s.tokens for s in sinks] == expected
    assert max(model.decode_batch_sizes) == 4
    assert all(s.done.finish_reason == "length" for s in sinks)


def test_max_batch_one_is_one_at_a_time(scheduler_factory):
    model = FakeModel()
    scheduler = scheduler_factory(engine=make_engine(model), max_batch=1)
    pairs = [request(text, 10) for text in PROMPTS]
    for req, _ in pairs:
        scheduler.submit(req)
    for _, sink in pairs:
        sink.wait()
    assert set(model.decode_batch_sizes) == {1}
    assert [s.tokens for _, s in pairs] == [solo(t, 10) for t in PROMPTS]


def test_request_joining_a_running_batch(scheduler_factory):
    model = FakeModel()
    model.delay_s = 0.003
    scheduler = scheduler_factory(engine=make_engine(model))
    first, first_sink = request("the quick brown fox", 150)
    scheduler.submit(first)
    wait_until(lambda: len(first_sink.tokens) >= 10, "first request to reach 10 tokens")
    second, second_sink = request("hello world", 40)
    scheduler.submit(second)
    first_sink.wait()
    second_sink.wait()
    assert 2 in model.decode_batch_sizes
    assert first_sink.tokens == solo("the quick brown fox", 150)
    assert second_sink.tokens == solo("hello world", 40)


def test_request_leaving_from_the_middle(scheduler_factory):
    model = FakeModel()
    model.gate = threading.Event()
    scheduler = scheduler_factory(engine=make_engine(model))
    lengths = {"the quick brown fox": 60, "hello world": 3, "x" * 30: 60}
    pairs = {}
    for text, max_tokens in lengths.items():
        req, sink = request(text, max_tokens)
        scheduler.submit(req)
        pairs[text] = sink
    model.gate.set()
    for sink in pairs.values():
        sink.wait()
    assert 3 in model.decode_batch_sizes
    assert len(pairs["hello world"].tokens) == 3
    for text, max_tokens in lengths.items():
        assert pairs[text].tokens == solo(text, max_tokens)


def test_cancel_one_row_inside_a_batch(scheduler_factory):
    model = FakeModel()
    model.delay_s = 0.003
    scheduler = scheduler_factory(engine=make_engine(model))
    texts = ["the quick brown fox", "hello world", "x" * 30]
    pairs = []
    for text in texts:
        req, sink = request(text, 120)
        scheduler.submit(req)
        pairs.append((req, sink))
    victim_req, victim_sink = pairs[1]
    wait_until(lambda: len(victim_sink.tokens) >= 8, "victim to produce tokens")
    victim_req.cancel.set()
    seen_at_cancel = len(victim_sink.tokens)
    for _, sink in pairs:
        sink.wait()
    assert victim_sink.done.finish_reason == "cancelled"
    assert len(victim_sink.tokens) <= seen_at_cancel + 3
    for text, (_, sink) in zip(texts, pairs, strict=True):
        if sink is not victim_sink:
            assert sink.tokens == solo(text, 120)


def test_cancel_while_waiting_never_prefills(scheduler_factory):
    model = FakeModel()
    model.gate = threading.Event()
    scheduler = scheduler_factory(engine=make_engine(model))
    blocker, blocker_sink = request("hello world", 5)
    scheduler.submit(blocker)
    wait_until(lambda: scheduler.stats()["prefilling"], "blocker to start prefilling")
    waiting, waiting_sink = request("the quick brown fox", 5)
    scheduler.submit(waiting)
    waiting.cancel.set()
    model.gate.set()
    waiting_sink.wait()
    blocker_sink.wait()
    assert waiting_sink.done.finish_reason == "cancelled"
    assert waiting_sink.tokens == []
    assert waiting.timing.t_admitted == 0.0
    assert waiting.prefill is None
    assert blocker_sink.tokens == solo("hello world", 5)


def test_cancel_during_prefill_never_joins(scheduler_factory):
    model = FakeModel()
    model.delay_s = 0.01
    scheduler = scheduler_factory(engine=make_engine(model, chunk=4))
    long_prompt = "x" * 120
    req, sink = request(long_prompt, 10)
    scheduler.submit(req)
    wait_until(lambda: req.prefill is not None and req.prefill.pos >= 8, "prefill to start")
    req.cancel.set()
    sink.wait()
    assert sink.done.finish_reason == "cancelled"
    assert sink.tokens == []
    assert req.prefill.pos < len(req.prompt_ids)
    assert model.decode_batch_sizes == []
    assert scheduler.stats()["active"] == 0


def test_temperature_zero_row_unaffected_by_a_sampled_row(scheduler_factory):
    model = FakeModel()
    model.gate = threading.Event()
    scheduler = scheduler_factory(engine=make_engine(model))
    greedy, greedy_sink = request("hello world", 40, temperature=0.0)
    hot, hot_sink = request("the quick brown fox", 40, temperature=1.2)
    scheduler.submit(hot)
    scheduler.submit(greedy)
    model.gate.set()
    greedy_sink.wait()
    hot_sink.wait()
    assert 2 in model.decode_batch_sizes
    assert greedy_sink.tokens == solo("hello world", 40)
    assert len(hot_sink.tokens) == 40


def test_batched_greedy_matches_per_row_sampling_in_a_mixed_batch(scheduler_factory):
    model = FakeModel()
    model.gate = threading.Event()
    scheduler = scheduler_factory(engine=make_engine(model), max_batch=6)
    greedy_texts = ["hello world", "alpha beta", "gamma"]
    greedy = [request(text, 30, temperature=0.0) for text in greedy_texts]
    debug_greedy, debug_sink = request("delta", 30, temperature=0.0, debug=True)
    hot = [request(text, 30, temperature=1.0) for text in ("the quick fox", "zzz")]
    everyone = [*greedy, *hot, (debug_greedy, debug_sink)]
    for req, _ in everyone:
        scheduler.submit(req)
    model.gate.set()
    for _, sink in everyone:
        sink.wait()
    assert max(model.decode_batch_sizes) >= 3
    for text, (_, sink) in zip(greedy_texts, greedy, strict=True):
        assert sink.tokens == solo(text, 30)


def test_greedy_row_matches_its_solo_run_next_to_sampled_rows(scheduler_factory):
    model = FakeModel()
    model.gate = threading.Event()
    scheduler = scheduler_factory(engine=make_engine(model), max_batch=4)
    greedy, greedy_sink = request("alpha", 30, temperature=0.0)
    hot = [
        request(text, 30, temperature=1.0, debug=debug)
        for text, debug in (("beta", True), ("gamma", False))
    ]
    for req, _ in [(greedy, greedy_sink), *hot]:
        scheduler.submit(req)
    model.gate.set()
    greedy_sink.wait()
    for _, sink in hot:
        sink.wait()
    assert max(model.decode_batch_sizes) >= 3
    assert greedy_sink.tokens == solo("alpha", 30)
    assert all(e.top5 is None for e in greedy_sink.events if isinstance(e, TokenEvent))
    assert all(
        e.top5 for e in hot[0][1].events if isinstance(e, TokenEvent) and e.token_id is not None
    )


def test_decode_launches_with_async_eval_and_never_blocks_on_eval(scheduler_factory, monkeypatch):
    launches = []
    blocking = []
    real_async, real_eval = mx.async_eval, mx.eval
    monkeypatch.setattr(mx, "async_eval", lambda *a: (launches.append(1), real_async(*a))[1])
    monkeypatch.setattr(
        mx,
        "eval",
        lambda *a: (blocking.append(_arrays(a)), real_eval(*a))[1],
    )
    model = FakeModel()
    model.gate = threading.Event()
    scheduler = scheduler_factory(engine=make_engine(model), max_batch=4)
    pairs = [request(t, 15, temperature=0.7, debug=t == "beta") for t in ("alpha", "beta", "gamma")]
    for req, _ in pairs:
        scheduler.submit(req)
    model.gate.set()
    for _, sink in pairs:
        sink.wait()
    assert max(model.decode_batch_sizes) >= 3
    assert len(launches) == len(model.decode_batch_sizes)
    assert not [
        a for arrays in blocking for a in arrays if a.ndim == 1 or a.shape[-1] == model.vocab
    ]


def test_next_step_is_launched_before_the_previous_tokens_are_read(scheduler_factory):
    engine = make_engine()
    events = []
    real_decode, real_read = engine.decode_step, None

    def decode_step(batch, tokens):
        events.append("model")
        return real_decode(batch, tokens)

    engine.decode_step = decode_step
    scheduler = scheduler_factory(engine=engine)
    real_read = scheduler._read_step

    def read_step(step):
        events.append("read")
        return real_read(step)

    scheduler._read_step = read_step
    req, sink = request("hello world", 6)
    scheduler.submit(req)
    sink.wait()
    reads = [i for i, e in enumerate(events) if e == "read"]
    assert len(reads) == 6
    assert events.count("model") == 7
    for n, at in enumerate(reads):
        assert events[:at].count("model") == n + 2


def test_prefix_cache_hit_inside_a_batch_matches_solo(scheduler_factory):
    engine = make_engine(chunk=5)
    engine.model.delay_s = 0.003
    scheduler = scheduler_factory(engine=engine)

    def chat(user: str):
        messages = [
            {"role": "system", "content": "You are a helpful and brief assistant."},
            {"role": "user", "content": user},
        ]
        ids = engine.encode_chat(messages)
        return request(user, 60, ids=ids, prefix_key=engine.prefix_key(messages, ids, True))

    first, first_sink = chat("hi there")
    scheduler.submit(first)
    wait_until(lambda: len(first_sink.tokens) >= 5, "first request to decode")
    second, second_sink = chat("what is two plus two")
    scheduler.submit(second)
    first_sink.wait()
    second_sink.wait()

    assert len(first.prefix_key) > 5
    assert len(first.prefix_key) % 5 != 0
    assert not first_sink.done.stats["prefix_cache_hit"]
    assert second_sink.done.stats["prefix_cache_hit"]
    assert second_sink.done.stats["cached_prefix_tokens"] == len(second.prefix_key)
    cached = engine.prefix_cache.get(tuple(second.prompt_ids[: len(second.prefix_key)]))
    assert cached[0].offset == len(second.prefix_key)

    for req, sink in ((first, first_sink), (second, second_sink)):
        reference = make_scheduler(max_batch=1)
        try:
            alone, alone_sink = request("ref", 60, ids=req.prompt_ids)
            reference.submit(alone)
            alone_sink.wait()
        finally:
            reference.shutdown()
        assert sink.tokens == alone_sink.tokens


def test_queue_full_context_limit_and_max_tokens_clamp(scheduler_factory):
    model = FakeModel()
    model.gate = threading.Event()
    scheduler = scheduler_factory(engine=make_engine(model), max_batch=2, max_queue=2)
    sinks = []
    first, first_sink = request("hello world", 5)
    scheduler.submit(first)
    sinks.append(first_sink)
    wait_until(lambda: scheduler.stats()["prefilling"], "first request to start prefilling")
    for text in ("ab", "bc"):
        req, sink = request(text, 5)
        scheduler.submit(req)
        sinks.append(sink)
    rejected, _ = request("cd", 5)
    with pytest.raises(QueueFullError):
        scheduler.submit(rejected)
    assert scheduler.stats()["totals"]["rejected_429"] == 1
    assert scheduler.stats()["waiting"] == 2
    model.gate.set()
    for sink in sinks:
        sink.wait()
    assert all(s.done.finish_reason == "length" for s in sinks)


def test_context_limits(scheduler_factory):
    scheduler = scheduler_factory(max_context=50)
    too_long, _ = request(ids=[1] * 50)
    with pytest.raises(ContextTooLongError):
        scheduler.submit(too_long)

    req, sink = request(ids=[1, 2, 3] * 10, max_tokens=100)
    scheduler.submit(req)
    assert req.params.max_tokens == 20
    sink.wait()
    assert sink.done.finish_reason == "length"
    assert len(sink.tokens) == 20


def test_stop_string_across_token_boundaries(scheduler_factory):
    full = "".join(chr(ord("a") + t % 26) for t in solo("hello world", 30))
    stop = full[6:9]
    cut = full.find(stop)
    scheduler = scheduler_factory()
    req, sink = request("hello world", 30, stop=[stop])
    scheduler.submit(req)
    sink.wait()
    assert sink.done.finish_reason == "stop"
    assert sink.text == full[:cut]
    assert stop not in sink.text
    for event in sink.events:
        if isinstance(event, TokenEvent):
            assert stop not in event.text


def test_partial_stop_text_is_flushed_when_the_request_ends_otherwise(scheduler_factory):
    full = "".join(chr(ord("a") + t % 26) for t in solo("hello world", 10))
    stop = full[-1] + "#"
    scheduler = scheduler_factory()
    req, sink = request("hello world", 10, stop=[stop])
    scheduler.submit(req)
    sink.wait()
    assert sink.done.finish_reason == "length"
    assert sink.text == full


def test_eos_is_not_emitted(scheduler_factory):
    reference = solo("hello world", 30)
    eos = reference[7]
    first_eos = reference.index(eos)
    scheduler = scheduler_factory(engine=make_engine(eos={eos}))
    req, sink = request("hello world", 30)
    scheduler.submit(req)
    sink.wait()
    assert sink.done.finish_reason == "stop"
    assert sink.tokens == reference[:first_eos]


def test_decode_error_fails_all_active_requests_and_loop_survives(scheduler_factory, caplog):
    model = FakeModel()
    model.delay_s = 0.003
    scheduler = scheduler_factory(engine=make_engine(model))
    first, first_sink = request("hello world", 500)
    scheduler.submit(first)
    wait_until(lambda: len(first_sink.tokens) >= 3, "first request to decode")
    second, second_sink = request("the quick brown fox", 500)
    scheduler.submit(second)
    wait_until(lambda: 2 in model.decode_batch_sizes, "a batch of two")
    model.fail_decode_calls = 1
    first_sink.wait()
    second_sink.wait()
    assert isinstance(first_sink.done, ErrorEvent)
    assert isinstance(second_sink.done, ErrorEvent)
    assert scheduler.stats()["active"] == 0

    model.delay_s = 0.0
    third, third_sink = request("x" * 30, 20)
    scheduler.submit(third)
    third_sink.wait()
    assert isinstance(third_sink.done, DoneEvent)
    assert third_sink.tokens == solo("x" * 30, 20)
    assert scheduler.stats()["totals"]["errors"] == 2
    failure = next(r for r in caplog.records if r.getMessage() == "decode step failed")
    assert set(failure.fields["request_ids"]) == {"hello world", "the quick brown fox"}


def test_prefill_error_fails_only_that_request(scheduler_factory):
    model = FakeModel()
    model.delay_s = 0.003
    model.fail_on_token = 7
    scheduler = scheduler_factory(engine=make_engine(model))
    healthy, healthy_sink = request("hello world", 80)
    scheduler.submit(healthy)
    wait_until(lambda: len(healthy_sink.tokens) >= 3, "healthy request to decode")
    poisoned, poisoned_sink = request(ids=[7, 40, 41], max_tokens=5)
    scheduler.submit(poisoned)
    poisoned_sink.wait()
    assert isinstance(poisoned_sink.done, ErrorEvent)

    after, after_sink = request("the quick brown fox", 20)
    scheduler.submit(after)
    healthy_sink.wait()
    after_sink.wait()
    assert healthy_sink.tokens == solo("hello world", 80)
    assert after_sink.tokens == solo("the quick brown fox", 20)


def test_shutdown_fails_in_flight_requests_and_stops_the_thread():
    model = FakeModel()
    model.delay_s = 0.003
    scheduler = make_scheduler(engine=make_engine(model), max_batch=1)
    active, active_sink = request("hello world", 5000)
    waiting, waiting_sink = request("the quick brown fox", 5)
    scheduler.submit(active)
    scheduler.submit(waiting)
    wait_until(lambda: len(active_sink.tokens) >= 3, "request to decode")
    scheduler.shutdown()
    assert not scheduler._thread.is_alive()
    for sink in (active_sink, waiting_sink):
        assert [type(e) for e in sink.events].count(ErrorEvent) == 1
        assert not any(isinstance(e, DoneEvent) for e in sink.events)
        assert (sink.done.message, sink.done.code) == ("server shutting down", "shutting_down")


def test_shutdown_during_a_decode_step_is_not_reported_as_cancelled():
    model = FakeModel()
    scheduler = make_scheduler(engine=make_engine(model), max_batch=2)
    active, active_sink = request("hello world", 5000)
    scheduler.submit(active)
    wait_until(lambda: len(active_sink.tokens) >= 3, "request to decode")
    model.gate = threading.Event()
    time.sleep(0.05)
    stopper = threading.Thread(target=scheduler.shutdown)
    stopper.start()
    wait_until(lambda: scheduler._stopping, "shutdown to start")
    model.gate.set()
    stopper.join(timeout=WAIT_S)
    assert isinstance(active_sink.done, ErrorEvent)
    assert active_sink.done.code == "shutting_down"


def test_done_stats_and_scheduler_stats(scheduler_factory):
    scheduler = scheduler_factory()
    req, sink = request("hello world", 12)
    scheduler.submit(req)
    sink.wait()
    stats = sink.done.stats
    for key in (
        "ttft_ms",
        "tpot_ms",
        "p95_itl_ms",
        "total_ms",
        "queue_wait_ms",
        "prompt_tokens",
        "cached_prefix_tokens",
        "prefix_cache_hit",
        "decode_tokens",
        "decode_tps",
        "peak_memory_gb",
    ):
        assert key in stats
    assert sink.done.completion_tokens == 12 == stats["decode_tokens"]
    assert sink.done.prompt_tokens == len("hello world")
    assert stats["ttft_ms"] > 0
    first = sink.events[0]
    assert first.itl_ms == 0.0
    assert first.step == 0
    assert first.batch_size == 1
    assert first.top5 is None

    snapshot = scheduler.stats()
    assert snapshot["active"] == 0
    assert snapshot["waiting"] == 0
    assert snapshot["prefilling"] is False
    assert snapshot["totals"] == {
        "requests": 1,
        "completed": 1,
        "rejected_429": 0,
        "cancelled": 0,
        "errors": 0,
        "tokens_generated": 12,
        "prompt_tokens_prefilled": 11,
        "prompt_tokens_cached": 0,
    }
    assert snapshot["max_batch"] == 4
    assert snapshot["max_queue"] == 8


def test_top5_only_when_debug(scheduler_factory):
    scheduler = scheduler_factory()
    req, sink = request("hello world", 3, debug=True)
    scheduler.submit(req)
    sink.wait()
    top5 = sink.events[0].top5
    assert len(top5) == 5
    assert top5[0][0] == sink.events[0].token_id
    assert mx.array([p for _, p in top5]).sum().item() <= 1.01


def test_idle_loop_does_not_spin(scheduler_factory):
    scheduler = scheduler_factory()
    turns = []
    waits = []
    idle = threading.Event()
    original_turn = scheduler._turn
    original_wait = scheduler._cond.wait

    def counting_turn():
        turns.append(1)
        original_turn()

    def recording_wait(timeout=None):
        waits.append((len(turns), timeout))
        idle.set()
        return original_wait(timeout)

    scheduler._turn = counting_turn
    scheduler._cond.wait = recording_wait
    assert idle.wait(WAIT_S), "the idle loop never went to sleep"
    turns_before_sleeping, timeout = waits[0]
    assert turns_before_sleeping <= 1
    assert timeout is not None and timeout > 0


def test_submit_after_shutdown_raises_and_queues_nothing():
    scheduler = make_scheduler()
    scheduler.shutdown()
    req, sink = request("hello", 5)
    with pytest.raises(SchedulerShutDownError, match="server shutting down"):
        scheduler.submit(req)
    assert scheduler.stats()["waiting"] == 0
    assert sink.events == []


def test_rejected_submit_leaves_request_params_alone(scheduler_factory):
    model = FakeModel()
    model.gate = threading.Event()
    scheduler = scheduler_factory(engine=make_engine(model), max_queue=1, max_context=50)
    try:
        first, _ = request("hello world", 5)
        scheduler.submit(first)
        wait_until(lambda: scheduler.stats()["prefilling"], "first request to start prefilling")
        second, _ = request("ab", 5)
        scheduler.submit(second)
        rejected, _ = request(ids=[1, 2, 3], max_tokens=100, stop=["", "x"])
        with pytest.raises(QueueFullError):
            scheduler.submit(rejected)
        assert rejected.params.max_tokens == 100
        assert rejected.params.stop == ["", "x"]
    finally:
        model.gate.set()


def test_cancel_during_the_last_prefill_chunk_never_joins(scheduler_factory):
    engine = make_engine(chunk=512)
    scheduler = scheduler_factory(engine=engine)
    original = engine.prefill_step
    req, sink = request("hello world", 10)

    def cancelling_prefill_step(prefill, budget):
        done = original(prefill, budget)
        req.cancel.set()
        return done

    engine.prefill_step = cancelling_prefill_step
    rows_added = []
    add_row = scheduler._batch.add_row

    def counting_add_row(cache):
        rows_added.append(1)
        return add_row(cache)

    scheduler._batch.add_row = counting_add_row
    scheduler.submit(req)
    sink.wait()
    assert sink.done.finish_reason == "cancelled"
    assert sink.tokens == []
    assert req.prefill.cache is None
    assert rows_added == []
    assert engine.model.decode_batch_sizes == []


def test_token_times_are_pruned_without_polling_stats(scheduler_factory):
    scheduler = scheduler_factory()
    scheduler.metrics.token_times.extend([time.monotonic() - 100.0] * 500)
    req, sink = request("hello world", 5)
    scheduler.submit(req)
    sink.wait()
    assert len(scheduler.metrics.token_times) <= 5


def test_loop_never_sleeps_while_requests_are_waiting(scheduler_factory):
    scheduler = scheduler_factory(max_batch=1, max_queue=16)
    slept_with_work_waiting = []
    original_wait = scheduler._cond.wait

    def recording_wait(timeout=None):
        if scheduler._waiting:
            slept_with_work_waiting.append(len(scheduler._waiting))
        return original_wait(timeout)

    scheduler._cond.wait = recording_wait
    pairs = [request(f"q{n}", 1) for n in range(10)]
    for req, _ in pairs:
        scheduler.submit(req)
    for _, sink in pairs:
        sink.wait()
    assert slept_with_work_waiting == []


class TailingDetokenizer(FakeDetokenizer):
    def finalize(self) -> None:
        self.last_segment = "!"


class TailingTokenizer(FakeTokenizer):
    @property
    def detokenizer(self) -> TailingDetokenizer:
        return TailingDetokenizer(self)


def test_stop_completed_by_the_final_flush_is_not_leaked(scheduler_factory):
    full = "".join(chr(ord("a") + t % 26) for t in solo("hello world", 10))
    engine = make_engine()
    engine.tokenizer = TailingTokenizer(engine.model.vocab)
    scheduler = scheduler_factory(engine=engine)
    req, sink = request("hello world", 10, stop=[full[-1] + "!"])
    scheduler.submit(req)
    sink.wait()
    assert sink.done.finish_reason == "stop"
    assert sink.text == full[:-1]


def test_decode_tps_counts_intervals_between_tokens(scheduler_factory):
    scheduler = scheduler_factory()
    req, _ = request("hello")
    req.timing.t_first_token, req.timing.t_last_token, req.generated = 1.0, 3.0, 11
    assert scheduler._stats_for(req)["decode_tps"] == 5.0
    req.generated = 1
    assert scheduler._stats_for(req)["decode_tps"] == 0.0


def test_check_admission_counts_rejection_and_refuses_after_shutdown(scheduler_factory):
    model = FakeModel()
    model.gate = threading.Event()
    scheduler = scheduler_factory(engine=make_engine(model), max_batch=1, max_queue=1)
    sinks = []
    for text in ("hello world", "ab"):
        req, sink = request(text, 2)
        scheduler.submit(req)
        sinks.append(sink)
        if text == "hello world":
            wait_until(lambda: scheduler.stats()["prefilling"], "prefill to start")
    with pytest.raises(QueueFullError):
        scheduler.check_admission()
    assert scheduler.stats()["totals"]["rejected_429"] == 1
    model.gate.set()
    for sink in sinks:
        sink.wait()
    scheduler.check_admission()
    scheduler.shutdown()
    with pytest.raises(SchedulerShutDownError):
        scheduler.check_admission()


def test_zero_decode_tps_is_not_averaged(scheduler_factory):
    scheduler = scheduler_factory()
    req, _ = request("hello")
    req.timing.t_first_token = req.timing.t_last_token = 1.0
    req.generated = 1
    scheduler._finish(req, "length")
    assert list(scheduler.metrics.recent_decode_tps) == []
    req.timing.t_last_token, req.generated = 3.0, 11
    scheduler._finish(req, "length")
    assert list(scheduler.metrics.recent_decode_tps) == [5.0]


def test_sampling_failure_fails_active_rows_but_not_the_prefilling_request(
    scheduler_factory, monkeypatch
):
    model = FakeModel()
    model.delay_s = 0.003
    scheduler = scheduler_factory(engine=make_engine(model, chunk=2), max_batch=4)
    active, active_sink = request("hello world", 500, temperature=0.7)
    scheduler.submit(active)
    wait_until(lambda: len(active_sink.tokens) >= 3, "first request to decode")
    long_prompt, long_sink = request(ids=[5 + i % 20 for i in range(150)], max_tokens=5)
    scheduler.submit(long_prompt)
    wait_until(lambda: scheduler.stats()["prefilling"], "second request to prefill")

    real_sample = scheduler_module.sample_batch
    failures = []

    def sample_once_broken(*args):
        if not failures:
            failures.append(1)
            raise RuntimeError("sampler broke")
        return real_sample(*args)

    monkeypatch.setattr(scheduler_module, "sample_batch", sample_once_broken)
    active_sink.wait()
    long_sink.wait()
    assert isinstance(active_sink.done, ErrorEvent)
    assert isinstance(long_sink.done, DoneEvent)


def test_row_finished_before_a_sampling_failure_is_not_failed_again(scheduler_factory, monkeypatch):
    real_sample = scheduler_module.sample_batch
    calls = []

    def broken_after_three_steps(*args):
        calls.append(1)
        if len(calls) > 3:
            raise RuntimeError("sampler broke")
        return real_sample(*args)

    monkeypatch.setattr(scheduler_module, "sample_batch", broken_after_three_steps)
    model = FakeModel()
    model.gate = threading.Event()
    scheduler = scheduler_factory(engine=make_engine(model), max_batch=4)
    finishing, finishing_sink = request("hello world", 2)
    scheduler.submit(finishing)
    wait_until(lambda: scheduler.stats()["prefilling"], "first prefill to start")
    failing, failing_sink = request("the quick brown fox", 20, temperature=0.7)
    scheduler.submit(failing)
    model.gate.set()
    finishing_sink.wait()
    failing_sink.wait()

    assert [type(e) for e in finishing_sink.events] == [TokenEvent, TokenEvent, DoneEvent]
    assert isinstance(failing_sink.done, ErrorEvent)
    totals = scheduler.stats()["totals"]
    assert totals["completed"] == 1
    assert totals["errors"] == 1


def reference_tokens(text: str, count: int) -> list[int]:
    return reference_ids(prompt(text), count)


def reference_ids(ids: list[int], count: int) -> list[int]:
    model = FakeModel()
    cache = make_fake_cache(model)
    logits = model(mx.array([ids], dtype=mx.int32), cache=cache)[0, -1]
    out = []
    for _ in range(count):
        token = int(mx.argmax(logits).item())
        out.append(token)
        logits = model(mx.array([[token]], dtype=mx.int32), cache=cache)[0, -1]
    return out


def test_scheduler_output_matches_a_plain_unbatched_model_run(scheduler_factory):
    scheduler = scheduler_factory(max_batch=4)
    pairs = [request(text, 12) for text in PROMPTS]
    for req, _ in pairs:
        scheduler.submit(req)
    for (_, sink), text in zip(pairs, PROMPTS, strict=True):
        sink.wait()
        assert sink.tokens == reference_tokens(text, 12)


def _arrays(value):
    if isinstance(value, mx.array):
        return [value]
    if isinstance(value, list | tuple):
        return [a for v in value for a in _arrays(v)]
    return []


def test_prefill_evaluates_only_cache_state(monkeypatch):
    evaluated = []
    real_eval = mx.eval

    def spy(*args):
        evaluated.extend(_arrays(args))
        real_eval(*args)

    monkeypatch.setattr(mx, "eval", spy)
    engine = make_engine(chunk=4)
    prefill = Prefill(list(range(1, 11)), None)
    engine.start_prefill(prefill)
    steps = 1
    while not engine.prefill_step(prefill, 4):
        steps += 1

    assert steps == 3
    assert len(evaluated) == steps * 2 * engine.model.n_layers
    assert all(engine.model.vocab not in a.shape for a in evaluated)


def test_prefill_leaves_the_last_token_and_snapshots_the_prefix():
    engine = make_engine(chunk=4)
    prefill = Prefill(list(range(1, 11)), tuple(range(1, 7)))
    engine.start_prefill(prefill)
    while not engine.prefill_step(prefill, 4):
        pass
    assert prefill.pos == 9
    assert prefill.cache[0].offset == 9
    assert engine.prefix_cache.get(tuple(range(1, 7)))[0].offset == 6


def test_prefix_as_long_as_the_prompt_is_ignored():
    engine = make_engine()
    messages = [{"role": "system", "content": "abc"}]
    text = engine.tokenizer.apply_chat_template(messages, tokenize=False)
    system_ids = engine.tokenizer.encode(text)
    assert engine.prefix_key(messages, system_ids, True) is None
    assert engine.prefix_key(messages, [*system_ids, 1], True) == tuple(system_ids)
    assert engine.prefix_key(messages, [*system_ids, 1], False) is None


def test_prompts_shorter_than_two_tokens_are_refused(scheduler_factory):
    scheduler = scheduler_factory()
    req, _ = request(ids=[5])
    with pytest.raises(PromptTooShortError):
        scheduler.submit(req)


def test_first_token_is_emitted_before_the_next_request_prefills(scheduler_factory):
    model = FakeModel()
    model.gate = threading.Event()
    engine = make_engine(model, chunk=12)
    order = []
    real_prefill_step = engine.prefill_step

    def recording_prefill_step(prefill, budget):
        order.append(("prefill", tuple(prefill.prompt_ids)))
        return real_prefill_step(prefill, budget)

    engine.prefill_step = recording_prefill_step
    scheduler = scheduler_factory(engine=engine)
    first, first_sink = request("hello world", 4)
    second, second_sink = request("the quick brown fox", 4)
    first_emit = first.emit
    first.emit = lambda event: (order.append(("emit", first.id)), first_emit(event))[1]
    scheduler.submit(first)
    scheduler.submit(second)
    model.gate.set()
    first_sink.wait()
    second_sink.wait()
    second_prefill = ("prefill", tuple(prompt("the quick brown fox")))
    assert order.index(("emit", "hello world")) < order.index(second_prefill)


def test_row_cancelled_right_after_joining_finishes_as_cancelled(scheduler_factory):
    scheduler = scheduler_factory()
    running, running_sink = request("hello world", 30)
    scheduler.submit(running)
    wait_until(lambda: len(running_sink.tokens) >= 2, "running request to decode")

    victim, victim_sink = request("the quick brown fox", 30)
    real_add_row = scheduler._batch.add_row

    def add_row_then_cancel(cache):
        real_add_row(cache)
        victim.cancel.set()

    scheduler._batch.add_row = add_row_then_cancel
    scheduler.submit(victim)
    victim_sink.wait()
    running_sink.wait()
    assert victim_sink.done.finish_reason == "cancelled"
    assert victim_sink.tokens == []
    assert running_sink.tokens == reference_tokens("hello world", 30)


def test_one_token_left_after_a_prefix_hit_joins_a_running_batch(scheduler_factory):
    engine = make_engine()
    scheduler = scheduler_factory(engine=engine)
    ids = list(range(1, 9))
    seed, seed_sink = request(ids=ids, prefix_len=7, max_tokens=2)
    scheduler.submit(seed)
    seed_sink.wait()

    running, running_sink = request("hello world", 40)
    scheduler.submit(running)
    wait_until(lambda: len(running_sink.tokens) >= 3, "running request to decode")
    joiner, joiner_sink = request(ids=ids, prefix_len=7, max_tokens=10)
    scheduler.submit(joiner)
    joiner_sink.wait()
    running_sink.wait()

    assert joiner.prefill.prefix_hit
    assert joiner_sink.tokens == reference_ids(ids, 10)
    assert running_sink.tokens == reference_tokens("hello world", 40)


def test_token_batch_size_is_the_number_of_rows_in_its_step(scheduler_factory):
    scheduler = scheduler_factory()
    req, sink = request("hello world", 5)
    scheduler.submit(req)
    sink.wait()
    sizes = [e.batch_size for e in sink.events if isinstance(e, TokenEvent)]
    assert sizes == [1] * 5


def submit_together(scheduler, pairs):
    with scheduler._cond:
        for req, _ in pairs:
            scheduler.submit(req)


def test_requests_arriving_together_are_prefilled_in_one_forward_pass(scheduler_factory):
    model = FakeModel()
    scheduler = scheduler_factory(engine=make_engine(model), max_batch=8)
    texts = ["hi", "hello world", "the quick brown fox", "abc", "zz top"]
    pairs = [request(text, 10) for text in texts]
    submit_together(scheduler, pairs)
    for _, sink in pairs:
        sink.wait()
    assert model.prefill_shapes == [(5, 18)]
    for text, (_, sink) in zip(texts, pairs, strict=True):
        assert sink.tokens == reference_tokens(text, 10)


def test_group_budget_splits_requests_and_keeps_fifo_order(scheduler_factory):
    model = FakeModel()
    scheduler = scheduler_factory(engine=make_engine(model, chunk=8), max_batch=8)
    pairs = [request(text, 6) for text in ("abcde", "fghij", "klmno")]
    submit_together(scheduler, pairs)
    for _, sink in pairs:
        sink.wait()
    assert model.prefill_shapes == [(2, 4), (1, 4)]
    for text, (_, sink) in zip(("abcde", "fghij", "klmno"), pairs, strict=True):
        assert sink.tokens == reference_tokens(text, 6)


def test_group_is_limited_by_free_batch_slots(scheduler_factory):
    model = FakeModel()
    scheduler = scheduler_factory(engine=make_engine(model), max_batch=2)
    pairs = [request(text, 4) for text in ("abcde", "fghij", "klmno")]
    submit_together(scheduler, pairs)
    for _, sink in pairs:
        sink.wait()
    assert model.prefill_shapes[0] == (2, 4)


def test_group_with_a_cached_prefix_uses_one_pass_and_matches_reference(scheduler_factory):
    model = FakeModel()
    scheduler = scheduler_factory(engine=make_engine(model), max_batch=8)
    prefix = [3, 9, 14, 20, 5, 7]
    seed, seed_sink = request(ids=[*prefix, 11, 12, 13], max_tokens=3, prefix_len=len(prefix))
    scheduler.submit(seed)
    seed_sink.wait()
    model.prefill_shapes.clear()
    suffixes = [[1, 2], [4, 5, 6, 8], [30]]
    pairs = [
        request(ids=[*prefix, *suffix], max_tokens=8, prefix_len=len(prefix)) for suffix in suffixes
    ]
    submit_together(scheduler, pairs)
    for _, sink in pairs:
        sink.wait()
    assert model.prefill_shapes == [(3, 3)]
    for suffix, (_, sink) in zip(suffixes, pairs, strict=True):
        assert sink.tokens == reference_ids([*prefix, *suffix], 8)
        assert sink.done.stats["prefix_cache_hit"] is True


def test_cache_misses_and_hits_are_not_mixed_in_one_group(scheduler_factory):
    model = FakeModel()
    scheduler = scheduler_factory(engine=make_engine(model), max_batch=8)
    prefix = [3, 9, 14, 20]
    seed, seed_sink = request(ids=[*prefix, 11, 12], max_tokens=2, prefix_len=len(prefix))
    scheduler.submit(seed)
    seed_sink.wait()
    model.prefill_shapes.clear()
    hit, hit_sink = request(ids=[*prefix, 1, 2, 3], max_tokens=4, prefix_len=len(prefix))
    miss, miss_sink = request(ids=[40, 41, 42, 43, 44, 45], max_tokens=4)
    submit_together(scheduler, [(hit, hit_sink), (miss, miss_sink)])
    hit_sink.wait()
    miss_sink.wait()
    assert sorted(model.prefill_shapes) == [(1, 2), (1, 5)]
    assert hit_sink.tokens == reference_ids([*prefix, 1, 2, 3], 4)
    assert miss_sink.tokens == reference_ids([40, 41, 42, 43, 44, 45], 4)


def test_long_prompt_is_prefilled_alone_in_chunks_while_rows_keep_decoding(scheduler_factory):
    model = FakeModel()
    model.delay_s = 0.002
    scheduler = scheduler_factory(engine=make_engine(model, chunk=8), max_batch=8)
    running, running_sink = request("hello", 400)
    scheduler.submit(running)
    wait_until(lambda: len(running_sink.tokens) >= 2, "first request to decode")
    model.prefill_shapes.clear()
    long_ids = [5 + i % 20 for i in range(40)]
    short, short_sink = request("abc", 3)
    long, long_sink = request(ids=long_ids, max_tokens=3)
    submit_together(scheduler, [(long, long_sink), (short, short_sink)])
    wait_until(lambda: scheduler.stats()["prefilling"], "long prompt to prefill")
    before = len(running_sink.tokens)
    long_sink.wait()
    short_sink.wait()
    assert long_sink.tokens == reference_ids(long_ids, 3)
    assert all(b == 1 for b, _ in model.prefill_shapes[:5])
    assert len(running_sink.tokens) > before
    running.cancel.set()


def test_prompt_is_read_in_small_chunks_only_while_others_are_writing():
    model = FakeModel()
    scheduler = manual_scheduler(engine=make_engine(model, chunk=16, busy_chunk=4), max_batch=4)
    long_ids = [5 + i % 20 for i in range(21)]

    alone, alone_sink = request(ids=long_ids, max_tokens=3)
    scheduler.submit(alone)
    run_turns(scheduler, [alone_sink])
    assert model.prefill_shapes == [(1, 16), (1, 4)]

    running, running_sink = request("hello", 60)
    scheduler.submit(running)
    while len(running_sink.tokens) < 2:
        scheduler._turn()
    model.prefill_shapes.clear()
    joining, joining_sink = request(ids=long_ids, max_tokens=3)
    scheduler.submit(joining)
    written = []
    while not joining_sink.tokens:
        scheduler._turn()
        written.append(len(running_sink.tokens))
    assert model.prefill_shapes == [(1, 4)] * 5
    assert all(later > earlier for earlier, later in pairwise(written))

    run_turns(scheduler, [joining_sink, running_sink])
    assert alone_sink.tokens == joining_sink.tokens == reference_ids(long_ids, 3)
    assert running_sink.tokens == reference_tokens("hello", 60)


def test_group_joining_a_running_batch_keeps_the_small_budget():
    model = FakeModel()
    scheduler = manual_scheduler(engine=make_engine(model, chunk=64, busy_chunk=8), max_batch=8)
    running, running_sink = request("hello", 40)
    scheduler.submit(running)
    while len(running_sink.tokens) < 2:
        scheduler._turn()
    model.prefill_shapes.clear()
    pairs = [request(text, 4) for text in ("abcd", "abce", "abcf", "abcg")]
    for req, _ in pairs:
        scheduler.submit(req)
    run_turns(scheduler, [running_sink, *(sink for _, sink in pairs)])
    assert model.prefill_shapes == [(2, 3), (2, 3)]
    for req, sink in pairs:
        assert sink.tokens == reference_ids(req.prompt_ids, 4)


def test_small_chunks_still_store_the_system_prompt_and_can_be_cancelled():
    model = FakeModel()
    engine = make_engine(model, chunk=64, busy_chunk=4)
    scheduler = manual_scheduler(engine=engine, max_batch=4)
    running, running_sink = request("hello", 80)
    scheduler.submit(running)
    while len(running_sink.tokens) < 2:
        scheduler._turn()
    prefix = list(range(1, 11))
    first, first_sink = request(ids=[*prefix, 40, 41, 42], max_tokens=3, prefix_len=len(prefix))
    scheduler.submit(first)
    run_turns(scheduler, [first_sink])
    assert engine.prefix_cache.has(tuple(prefix))
    assert first_sink.tokens == reference_ids(first.prompt_ids, 3)

    stopped, stopped_sink = request(ids=list(range(1, 40)), max_tokens=3)
    scheduler.submit(stopped)
    scheduler._turn()
    scheduler._turn()
    stopped.cancel.set()
    run_turns(scheduler, [stopped_sink, running_sink])
    assert stopped_sink.done.finish_reason == "cancelled"
    assert 0 < stopped.prefill.pos < 38
    assert running_sink.tokens == reference_tokens("hello", 80)


def test_cancel_of_one_member_during_group_prefill_leaves_the_others(scheduler_factory):
    model = FakeModel()
    model.gate = threading.Event()
    scheduler = scheduler_factory(engine=make_engine(model), max_batch=8)
    pairs = [request(text, 6) for text in ("abcde", "fghij", "klmno")]
    submit_together(scheduler, pairs)
    wait_until(lambda: len(scheduler.stats()["rows"]) == 3, "group to prefill")
    pairs[1][0].cancel.set()
    model.gate.set()
    for _, sink in pairs:
        sink.wait()
    assert pairs[1][1].done.finish_reason == "cancelled"
    assert pairs[1][1].tokens == []
    for text, index in (("abcde", 0), ("klmno", 2)):
        assert pairs[index][1].tokens == reference_tokens(text, 6)


def test_prefill_error_fails_only_that_group(scheduler_factory):
    model = FakeModel()
    model.delay_s = 0.002
    scheduler = scheduler_factory(engine=make_engine(model), max_batch=8)
    running, running_sink = request("hello", 30)
    scheduler.submit(running)
    wait_until(lambda: len(running_sink.tokens) >= 2, "first request to decode")
    model.fail_on_token = 63
    bad = [
        request(ids=[1, 2, 63, 4, 5], max_tokens=3),
        request(ids=[7, 8, 9, 10, 11], max_tokens=3),
    ]
    submit_together(scheduler, bad)
    for _, sink in bad:
        sink.wait()
    assert all(isinstance(sink.done, ErrorEvent) for _, sink in bad)
    running_sink.wait()
    assert isinstance(running_sink.done, DoneEvent)
    model.fail_on_token = None
    later, later_sink = request("after", 4)
    scheduler.submit(later)
    later_sink.wait()
    assert isinstance(later_sink.done, DoneEvent)


def test_stats_lists_every_request_of_a_group_as_prefill(scheduler_factory):
    model = FakeModel()
    model.gate = threading.Event()
    scheduler = scheduler_factory(engine=make_engine(model), max_batch=8)
    pairs = [request(text, 3) for text in ("abcde", "fghij")]
    submit_together(scheduler, pairs)
    wait_until(lambda: scheduler.stats()["prefilling"], "group to prefill")
    stats = scheduler.stats()
    model.gate.set()
    assert [r["state"] for r in stats["rows"]] == ["prefill", "prefill"]
    assert {r["id"] for r in stats["rows"]} == {"abcde", "fghij"}
    for _, sink in pairs:
        sink.wait()


def test_group_prefills_from_scratch_when_the_cached_prefix_expires_meanwhile(
    scheduler_factory, monkeypatch
):
    model = FakeModel()
    engine = make_engine(model)
    scheduler = scheduler_factory(engine=engine, max_batch=8)
    prefix = [3, 9, 14, 20, 5, 7]
    seed, seed_sink = request(ids=[*prefix, 11, 12], max_tokens=2, prefix_len=len(prefix))
    scheduler.submit(seed)
    seed_sink.wait()
    monkeypatch.setattr(engine.prefix_cache, "get", lambda key, count=True: None)
    model.prefill_shapes.clear()
    suffixes = [[1, 2], [4, 5, 6]]
    pairs = [request(ids=[*prefix, *s], max_tokens=6, prefix_len=len(prefix)) for s in suffixes]
    submit_together(scheduler, pairs)
    for _, sink in pairs:
        sink.wait()
    assert model.prefill_shapes == [(2, 8)]
    for suffix, (_, sink) in zip(suffixes, pairs, strict=True):
        assert sink.tokens == reference_ids([*prefix, *suffix], 6)
        assert sink.done.stats["prefix_cache_hit"] is False


def manual_scheduler(**kwargs):
    """A scheduler whose loop thread is stopped, so a test can call _turn() itself."""
    scheduler = make_scheduler(**kwargs)
    scheduler.shutdown()
    scheduler._stopping = False
    return scheduler


def run_turns(scheduler, sinks, limit=200):
    for _ in range(limit):
        if all(sink.finished.is_set() for sink in sinks):
            return
        scheduler._turn()
    raise AssertionError("requests did not finish")


def test_row_failing_in_its_own_work_fails_only_that_row(scheduler_factory, monkeypatch):
    engine = make_engine()
    calls = []
    real = type(engine.tokenizer).detokenizer

    class BadDetokenizer(FakeDetokenizer):
        def add_token(self, token_id):
            raise RuntimeError("detokenizer broke")

    def detokenizer(self):
        calls.append(1)
        return BadDetokenizer(self) if len(calls) == 2 else real.fget(self)

    monkeypatch.setattr(type(engine.tokenizer), "detokenizer", property(detokenizer))
    scheduler = scheduler_factory(engine=engine, max_batch=4)
    pairs = [request("hello world", 20), request("the quick brown fox", 20)]
    submit_together(scheduler, pairs)
    for _, sink in pairs:
        sink.wait()
    assert sink_ok(pairs[0][1], "hello world", 20)
    assert isinstance(pairs[1][1].done, ErrorEvent)
    totals = scheduler.stats()["totals"]
    assert (totals["completed"], totals["errors"]) == (1, 1)


def sink_ok(sink, text, count):
    return isinstance(sink.done, DoneEvent) and sink.tokens == reference_tokens(text, count)


def test_cancel_while_a_step_is_in_flight_leaves_other_rows_exact():
    scheduler = manual_scheduler(max_batch=4)
    texts = ("alpha", "beta beta", "gamma ray")
    pairs = [request(text, 12) for text in texts]
    for req, _ in pairs:
        scheduler.submit(req)
    for _ in range(4):
        scheduler._turn()
    assert scheduler._inflight is not None
    pairs[1][0].cancel.set()
    run_turns(scheduler, [sink for _, sink in pairs])
    assert pairs[1][1].done.finish_reason == "cancelled"
    assert sink_ok(pairs[0][1], "alpha", 12)
    assert sink_ok(pairs[2][1], "gamma ray", 12)


def test_a_row_joins_in_the_turn_another_row_finishes():
    scheduler = manual_scheduler(max_batch=4)
    one, one_sink = request("alpha", 1)
    runner, runner_sink = request("gamma ray", 10)
    for req, _ in ((one, one_sink), (runner, runner_sink)):
        scheduler.submit(req)
    scheduler._turn()
    joiner, joiner_sink = request("the quick brown fox", 8)
    scheduler.submit(joiner)
    run_turns(scheduler, [one_sink, runner_sink, joiner_sink])
    assert sink_ok(one_sink, "alpha", 1)
    assert sink_ok(runner_sink, "gamma ray", 10)
    assert sink_ok(joiner_sink, "the quick brown fox", 8)


def test_tokens_already_read_are_emitted_when_launching_the_next_step_fails(
    scheduler_factory, monkeypatch
):
    real_sample = scheduler_module.sample_batch
    calls = []

    def broken_third_launch(*args):
        calls.append(1)
        if len(calls) >= 3:
            raise RuntimeError("sampler broke")
        return real_sample(*args)

    monkeypatch.setattr(scheduler_module, "sample_batch", broken_third_launch)
    scheduler = scheduler_factory()
    req, sink = request("hello world", 2)
    scheduler.submit(req)
    sink.wait()
    assert isinstance(sink.done, DoneEvent)
    assert len(sink.tokens) == 2


def test_engine_load_bounds_the_mlx_buffer_pool(monkeypatch):
    limits = []
    monkeypatch.setattr(engine_module.mx, "set_cache_limit", limits.append)
    monkeypatch.setattr(engine_module, "load", lambda model_id: (FakeModel(), FakeTokenizer()))
    engine = engine_module.load_engine(Settings(prefill_chunk_size=256, prefill_chunk_busy=64))
    assert limits == [engine_module.BUFFER_POOL_BYTES]
    assert (engine.prefill_chunk_size, engine.busy_chunk_size) == (256, 64)


def test_stats_report_cache_memory_and_row_timestamps(scheduler_factory):
    model = FakeModel()
    model.delay_s = 0.003
    scheduler = scheduler_factory(engine=make_engine(model))
    req, sink = request("hello world", 400)
    scheduler.submit(req)
    wait_until(lambda: len(sink.tokens) >= 2, "request to decode")
    stats = scheduler.stats()
    row = stats["rows"][0]
    assert isinstance(stats["cache_memory_gb"], float)
    assert row["admitted_at"] <= row["first_token_at"] <= time.time()
    req.cancel.set()
    sink.wait()


def test_prefilling_rows_have_an_admission_time_and_no_first_token(scheduler_factory):
    model = FakeModel()
    model.gate = threading.Event()
    scheduler = scheduler_factory(engine=make_engine(model))
    req, sink = request("hello world", 3)
    scheduler.submit(req)
    wait_until(lambda: scheduler.stats()["prefilling"], "request to prefill")
    row = scheduler.stats()["rows"][0]
    model.gate.set()
    sink.wait()
    assert row["admitted_at"] > 0
    assert row["first_token_at"] is None


def test_group_never_runs_more_positions_than_the_prefill_budget(scheduler_factory):
    model = FakeModel()
    scheduler = scheduler_factory(engine=make_engine(model, chunk=20), max_batch=8)
    long_text = "x" * 17
    pairs = [request(long_text, 3), request("abc", 3), request("abd", 3)]
    submit_together(scheduler, pairs)
    for _, sink in pairs:
        sink.wait()
    assert model.prefill_shapes == [(1, 16), (2, 2)]
    assert all(b * n <= 20 for b, n in model.prefill_shapes)
    assert pairs[0][1].tokens == reference_tokens(long_text, 3)

    model.prefill_shapes.clear()
    pairs = [request("abc", 3), request("abd", 3), request(long_text, 3)]
    submit_together(scheduler, pairs)
    for _, sink in pairs:
        sink.wait()
    assert model.prefill_shapes == [(2, 2), (1, 16)]


def test_prefix_cache_counts_one_lookup_per_request_on_both_paths(scheduler_factory):
    model = FakeModel()
    engine = make_engine(model)
    scheduler = scheduler_factory(engine=engine, max_batch=8)
    prefix = [3, 9, 14, 20, 5, 7]

    def burst(suffixes):
        pairs = [request(ids=[*prefix, *s], max_tokens=2, prefix_len=len(prefix)) for s in suffixes]
        submit_together(scheduler, pairs)
        for _, sink in pairs:
            sink.wait()

    burst([[1, 2], [3, 4], [5, 6]])
    stats = engine.prefix_cache.stats()
    assert (stats["hits"], stats["misses"]) == (0, 3)
    burst([[7, 8], [9, 10], [11, 12], [13, 14]])
    stats = engine.prefix_cache.stats()
    assert (stats["hits"], stats["misses"]) == (4, 3)
    single, single_sink = request(ids=[*prefix, 1, 2], max_tokens=2, prefix_len=len(prefix))
    scheduler.submit(single)
    single_sink.wait()
    stats = engine.prefix_cache.stats()
    assert (stats["hits"], stats["misses"]) == (5, 3)


def test_a_failing_group_lookup_fails_that_request_and_loses_nothing(
    scheduler_factory, monkeypatch
):
    engine = make_engine()
    real = engine.cached_prefix
    calls = []

    def broken_once(key):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("lookup broke")
        return real(key)

    monkeypatch.setattr(engine, "cached_prefix", broken_once)
    scheduler = scheduler_factory(engine=engine)
    first, first_sink = request("hello world", 3)
    second, second_sink = request("abcde", 3)
    submit_together(scheduler, [(first, first_sink), (second, second_sink)])
    first_sink.wait()
    second_sink.wait()
    assert isinstance(first_sink.done, ErrorEvent)
    assert isinstance(second_sink.done, DoneEvent)


def test_a_failing_lookup_on_a_later_request_does_not_fail_the_head(scheduler_factory, monkeypatch):
    engine = make_engine()
    real = engine.tokens_to_prefill
    first, first_sink = request("hello world", 3)
    second, second_sink = request("abcde", 3)

    def broken_for_second(prompt_ids, key):
        if prompt_ids == second.prompt_ids:
            raise RuntimeError("lookup broke")
        return real(prompt_ids, key)

    monkeypatch.setattr(engine, "tokens_to_prefill", broken_for_second)
    scheduler = scheduler_factory(engine=engine)
    submit_together(scheduler, [(first, first_sink), (second, second_sink)])
    first_sink.wait()
    second_sink.wait()
    assert sink_ok(first_sink, "hello world", 3)
    assert isinstance(second_sink.done, ErrorEvent)


def test_group_formed_on_a_cached_prefix_that_is_cleared_keeps_the_prefill_budget(
    scheduler_factory, monkeypatch
):
    model = FakeModel()
    engine = make_engine(model, chunk=16)
    scheduler = scheduler_factory(engine=engine, max_batch=8)
    prefix = [3, 9, 14, 20, 5, 7, 11, 2, 6, 8]
    seed, seed_sink = request(ids=[*prefix, 11, 12], max_tokens=2, prefix_len=len(prefix))
    scheduler.submit(seed)
    seed_sink.wait()
    model.prefill_shapes.clear()
    take_group = scheduler._take_group
    cleared = []

    def take_then_clear():
        group = take_group()
        if not cleared:
            cleared.append(len(group))
            engine.prefix_cache.clear()
        return group

    monkeypatch.setattr(scheduler, "_take_group", take_then_clear)
    suffixes = [[1, 2], [4, 5], [6, 8]]
    pairs = [request(ids=[*prefix, *s], max_tokens=6, prefix_len=len(prefix)) for s in suffixes]
    submit_together(scheduler, pairs)
    for _, sink in pairs:
        sink.wait()
    assert cleared == [3]
    assert all(b * n <= 16 for b, n in model.prefill_shapes), model.prefill_shapes
    for suffix, (_, sink) in zip(suffixes, pairs, strict=True):
        assert sink.tokens == reference_ids([*prefix, *suffix], 6)


def expire_prefixes(cache):
    ttl = cache.ttl_seconds
    cache.ttl_seconds = -1
    cache.stats()
    cache.ttl_seconds = ttl


class Requeue:
    """Three requests that share a cached prefix, on a manual scheduler. The prefix expires
    right after the first group is formed (after every group with always=True), so that group
    no longer fits one chunk and goes back to the queue. `taken` lists the ids of each group
    the scheduler formed, in order."""

    def __init__(self, monkeypatch, prefix_len=10, chunk=16, always=False):
        self.model = FakeModel()
        self.engine = make_engine(self.model, chunk=chunk)
        self.cache = self.engine.prefix_cache
        self.scheduler = manual_scheduler(engine=self.engine, max_batch=8)
        self.chunk = chunk
        prefix = list(range(1, prefix_len + 1))
        seed, seed_sink = request("seed", 2, ids=[*prefix, 30, 31], prefix_len=prefix_len)
        self.scheduler.submit(seed)
        run_turns(self.scheduler, [seed_sink])
        self.model.prefill_shapes.clear()
        self.taken = []
        take_group = self.scheduler._take_group

        def take_then_expire():
            group = take_group()
            if always or not self.taken:
                expire_prefixes(self.cache)
            self.taken.append([r.id for r in group])
            return group

        monkeypatch.setattr(self.scheduler, "_take_group", take_then_expire)
        self.pairs = {
            name: request(name, 4, ids=[*prefix, 40 + i, 50 + i], prefix_len=prefix_len)
            for i, name in enumerate("abc")
        }
        for req, _ in self.pairs.values():
            self.scheduler.submit(req)

    def waiting(self):
        return [r.id for r in self.scheduler._waiting]

    def finish(self, *extra_sinks):
        run_turns(self.scheduler, [sink for _, sink in self.pairs.values()] + list(extra_sinks))

    def assert_exact(self, *names):
        for name in names:
            req, sink = self.pairs[name]
            assert sink.done.finish_reason == "length"
            assert sink.tokens == reference_ids(req.prompt_ids, 4)


def test_prefix_expiring_during_the_group_lookup_counts_each_request_once(monkeypatch):
    model = FakeModel()
    engine = make_engine(model, chunk=16)
    cache = engine.prefix_cache
    scheduler = manual_scheduler(engine=engine, max_batch=8)
    prefix = list(range(1, 11))
    seed, seed_sink = request("seed", 2, ids=[*prefix, 30, 31], prefix_len=len(prefix))
    scheduler.submit(seed)
    run_turns(scheduler, [seed_sink])
    model.prefill_shapes.clear()
    armed = []
    has, take_group = cache.has, scheduler._take_group

    def has_then_expire(key):
        found = has(key)
        if armed:
            armed.clear()
            expire_prefixes(cache)
        return found

    def take_then_arm():
        group = take_group()
        if len(group) == 3:
            armed.append(True)
        return group

    monkeypatch.setattr(cache, "has", has_then_expire)
    monkeypatch.setattr(scheduler, "_take_group", take_then_arm)
    pairs = [
        request(name, 4, ids=[*prefix, 40 + i, 50 + i], prefix_len=len(prefix))
        for i, name in enumerate("abc")
    ]
    for req, _ in pairs:
        scheduler.submit(req)
    run_turns(scheduler, [sink for _, sink in pairs])
    stats = cache.stats()
    assert (stats["hits"], stats["misses"]) == (3, 1)
    assert model.prefill_shapes == [(3, 1)]
    for req, sink in pairs:
        assert sink.tokens == reference_ids(req.prompt_ids, 4)


def test_request_cancelled_while_its_group_is_requeued_is_never_prefilled(monkeypatch):
    run = Requeue(monkeypatch)
    run.scheduler._turn()
    assert run.waiting() == ["a", "b", "c"]
    assert run.model.prefill_shapes == []
    cancelled, cancelled_sink = run.pairs["b"]
    cancelled.cancel.set()
    run.finish()
    assert run.taken == [["a", "b", "c"], ["a"], ["c"]]
    assert run.model.prefill_shapes == [(1, 10), (1, 1), (1, 1)]
    assert cancelled_sink.done.finish_reason == "cancelled"
    assert cancelled_sink.tokens == []
    assert cancelled.prefill.cache is None and cancelled.prefill.pos == 0
    assert run.scheduler.stats()["totals"]["cancelled"] == 1
    run.assert_exact("a", "c")


def test_later_arrival_does_not_overtake_a_requeued_group(monkeypatch):
    run = Requeue(monkeypatch)
    late, late_sink = request("late", 4)
    run.scheduler.submit(late)
    run.scheduler._turn()
    assert run.waiting() == ["a", "b", "c", "late"]
    run.finish(late_sink)
    assert run.taken == [["a", "b", "c"], ["a"], ["b", "c"], ["late"]]
    admitted = [run.pairs[name][0].timing.t_admitted for name in "abc"]
    assert admitted == sorted(admitted) and admitted[-1] <= late.timing.t_admitted
    run.assert_exact("a", "b", "c")
    assert late_sink.tokens == reference_tokens("late", 4)


def test_group_that_can_never_fit_one_chunk_ends_with_each_prompt_prefilled_alone(monkeypatch):
    run = Requeue(monkeypatch, prefix_len=20, always=True)
    run.finish()
    assert run.taken == [["a", "b", "c"], ["a"], ["b", "c"], ["b"], ["c"]]
    assert run.model.prefill_shapes == [(1, 16), (1, 4), (1, 1)] * 3
    assert run.waiting() == []
    run.assert_exact("a", "b", "c")


def test_stats_while_a_group_is_requeued_and_after_it_finishes(monkeypatch):
    run = Requeue(monkeypatch)
    run.scheduler._turn()
    stats = run.scheduler.stats()
    assert (stats["waiting"], stats["active"], stats["prefilling"]) == (3, 0, False)
    assert stats["rows"] == []
    assert stats["totals"]["requests"] == 4 and stats["totals"]["completed"] == 1

    run.scheduler._turn()
    stats = run.scheduler.stats()
    assert (stats["waiting"], stats["active"], stats["prefilling"]) == (2, 0, True)
    assert [(r["id"], r["state"]) for r in stats["rows"]] == [("a", "prefill")]

    run.finish()
    stats = run.scheduler.stats()
    assert (stats["waiting"], stats["active"], stats["prefilling"]) == (0, 0, False)
    assert stats["rows"] == []
    totals = stats["totals"]
    assert (totals["requests"], totals["completed"]) == (4, 4)
    assert (totals["cancelled"], totals["errors"]) == (0, 0)
    assert totals["tokens_generated"] == 2 + 3 * 4
    cache = run.cache.stats()
    assert (cache["hits"], cache["misses"]) == (2, 2)
    run.assert_exact("a", "b", "c")
