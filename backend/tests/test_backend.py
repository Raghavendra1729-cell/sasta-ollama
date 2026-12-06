import asyncio
import json
import threading
import time
import unittest
from unittest.mock import patch

import mlx.core as mx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api.chat import router as chat_router
from app.api.system import router as system_router
from app.config import Settings, _parse_origins
from app.schemas.chat import ChatMessage, ChatRequest
from app.services.cache import PrefixKVCache
from app.services.engine import LocalEngine, sample_next_token
from app.services.metrics import MetricsService
from app.services.scheduler import InferenceScheduler, QueueFullError


class _FakeLayer:
    def __init__(self, values: list[float]) -> None:
        self.keys = mx.array(values, dtype=mx.float32)
        self.values = mx.array(values, dtype=mx.float32)
        self.offset = len(values)

    @property
    def nbytes(self) -> int:
        return int(self.keys.nbytes + self.values.nbytes)


class _FakeDetokenizer:
    def __init__(self, vocab: dict[int, str]) -> None:
        self._vocab = vocab
        self.last_segment = ""

    def reset(self) -> None:
        self.last_segment = ""

    def add_token(self, token_id: int) -> None:
        self.last_segment = self._vocab.get(token_id, f"<{token_id}>")

    def finalize(self) -> None:
        self.last_segment = ""


class _FakeTokenizer:
    def __init__(self) -> None:
        self.eos_token_ids = {99}
        self._vocab = {1: "Hi", 2: " there", 3: "!", 99: "<eos>"}
        self.detokenizer = _FakeDetokenizer(self._vocab)

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=False) -> str:
        return "|".join(f"{m['role']}:{m['content']}" for m in messages) + (
            "|assistant:" if add_generation_prompt else ""
        )

    def encode(self, text: str) -> list[int]:
        return [ord(ch) % 50 + 1 for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self._vocab.get(tid, f"<{tid}>") for tid in ids)


class _FakeModel:
    """Deterministic stub model that records forward call shapes and returns scripted next tokens."""

    def __init__(self, scripted_next_ids: list[int], vocab_size: int = 100) -> None:
        self.scripted_next_ids = scripted_next_ids
        self.vocab_size = vocab_size
        self.call_shapes: list[tuple[int, ...]] = []
        self._step = 0

    def __call__(self, tokens: mx.array, cache=None) -> mx.array:
        self.call_shapes.append(tuple(tokens.shape))
        seq_len = int(tokens.shape[1])
        if cache is not None:
            cache[0].offset += seq_len

        target = self.scripted_next_ids[min(self._step, len(self.scripted_next_ids) - 1)]
        self._step += 1

        row = [-5.0] * self.vocab_size
        row[target] = 10.0
        logits = mx.array([[row] * seq_len], dtype=mx.float32)
        return logits


class _StubEngine:
    def __init__(self, token_delay_s: float = 0.0, fail_with: str | None = None) -> None:
        self.load_time_s = 0.01
        self.token_delay_s = token_delay_s
        self.fail_with = fail_with
        self.prefix_cache = PrefixKVCache(max_entries=4, max_memory_mb=16.0, ttl_seconds=60.0)

    def stream_generate(
        self,
        messages,
        max_tokens=16,
        temperature=0.7,
        top_k=40,
        top_p=0.9,
        use_prefix_cache=True,
        cancel_event=None,
    ):
        if self.fail_with:
            raise RuntimeError(self.fail_with)

        words = ["Hello", " from", " local", " mlx", "!"]
        emitted = 0
        for idx, w in enumerate(words[:max_tokens]):
            if cancel_event is not None and cancel_event.is_set():
                yield {
                    "token_id": None,
                    "text": "",
                    "itl_ms": 0.0,
                    "top_candidates": [],
                    "finish_reason": "cancelled",
                    "stats": {
                        "ttft_ms": 5.0,
                        "tpot_ms": 4.0,
                        "p95_itl_ms": 4.0,
                        "total_ms": 10.0,
                        "prompt_tokens": 10,
                        "cached_prefix_tokens": 0,
                        "prefix_cache_hit": False,
                        "decode_tokens": emitted,
                        "decode_tps": 100.0,
                        "peak_memory_gb": 0.1,
                    },
                }
                return
            if self.token_delay_s > 0:
                time.sleep(self.token_delay_s)
            emitted += 1
            yield {
                "token_id": emitted,
                "text": w,
                "itl_ms": 0.0 if idx == 0 else 12.5,
                "top_candidates": [{"token": w, "prob": 0.9}],
                "finish_reason": None,
                "stats": None,
            }

        yield {
            "token_id": None,
            "text": "",
            "itl_ms": 0.0,
            "top_candidates": [],
            "finish_reason": "stop" if max_tokens >= len(words) else "length",
            "stats": {
                "ttft_ms": 12.5,
                "tpot_ms": 12.5,
                "p95_itl_ms": 12.5,
                "total_ms": 40.0,
                "prompt_tokens": 12,
                "cached_prefix_tokens": 6 if use_prefix_cache else 0,
                "prefix_cache_hit": bool(use_prefix_cache),
                "decode_tokens": emitted,
                "decode_tps": 80.0,
                "peak_memory_gb": 0.1,
            },
        }


class TestConfigAndSchemas(unittest.TestCase):
    def test_parse_origins_strips_whitespace_and_empty_items(self):
        parsed = _parse_origins(" http://127.0.0.1:8000 , , http://localhost:5173 ")
        self.assertEqual(parsed, ("http://127.0.0.1:8000", "http://localhost:5173"))

    def test_settings_rejects_out_of_range_bounds(self):
        for kwargs in (
            {"port": 0},
            {"port": 70000},
            {"max_queue_size": 0},
            {"prefix_cache_max_entries": 0},
            {"prefix_cache_max_mb": 0},
            {"prefix_cache_ttl_s": -1},
            {"prefill_chunk_size": 0},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    Settings(**kwargs)

    def test_schema_rejects_invalid_messages_and_sampling_bounds(self):
        invalid_payloads = [
            {"messages": []},
            {"messages": [{"role": "user", "content": "   "}]},
            {"messages": [{"role": "admin", "content": "hi"}]},
            {"messages": [{"role": "user", "content": "hi"}], "top_p": 0.0},
            {"messages": [{"role": "user", "content": "hi"}], "temperature": 2.5},
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5000},
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ValidationError):
                    ChatRequest(**payload)

    def test_schema_accepts_valid_boundary_values(self):
        req = ChatRequest(
            messages=[ChatMessage(role="user", content="Hello")],
            temperature=0.0,
            top_k=0,
            top_p=1.0,
            max_tokens=1,
        )
        self.assertEqual(req.max_tokens, 1)
        self.assertEqual(req.temperature, 0.0)


class TestSamplingMath(unittest.TestCase):
    def test_greedy_returns_argmax_and_sorted_top5_probabilities(self):
        logits = mx.array([0.1, 2.5, 5.0, -1.0, 1.0, 3.0], dtype=mx.float32)
        tok, top5 = sample_next_token(logits, temperature=0.0)
        self.assertEqual(tok, 2)
        self.assertEqual(len(top5), 5)
        self.assertEqual(top5[0][0], 2)
        self.assertEqual(top5[1][0], 5)
        probs = [p for _, p in top5]
        self.assertEqual(probs, sorted(probs, reverse=True))
        self.assertLessEqual(sum(probs), 1.01)

    def test_higher_temperature_flattens_probability_distribution(self):
        logits = mx.array([3.0, 2.0, 1.0, 0.5, 0.0, -1.0], dtype=mx.float32)
        _, cool_top5 = sample_next_token(logits, temperature=0.3, top_k=0, top_p=1.0)
        _, hot_top5 = sample_next_token(logits, temperature=1.5, top_k=0, top_p=1.0)
        self.assertGreater(cool_top5[0][1], hot_top5[0][1])

    def test_top_k_restricts_support_to_top_k_tokens(self):
        logits = mx.array([10.0, 9.5, -5.0, -5.0, -5.0, -5.0], dtype=mx.float32)
        picks = {sample_next_token(logits, temperature=1.0, top_k=2, top_p=1.0)[0] for _ in range(25)}
        self.assertTrue(picks.issubset({0, 1}))

    def test_top_p_restricts_support_to_nucleus(self):
        logits = mx.array([12.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=mx.float32)
        picks = {sample_next_token(logits, temperature=1.0, top_k=0, top_p=0.5)[0] for _ in range(15)}
        self.assertEqual(picks, {0})


class TestPrefixKVCache(unittest.TestCase):
    def test_lru_eviction_ttl_expiry_and_clone_isolation(self):
        fake_now = [100.0]
        with patch("app.services.cache.time.monotonic", side_effect=lambda: fake_now[0]):
            cache = PrefixKVCache(max_entries=2, max_memory_mb=10.0, ttl_seconds=60.0)
            cache.put((1, 2), [_FakeLayer([1.0, 2.0, 3.0])])
            cache.put((3, 4), [_FakeLayer([4.0, 5.0, 6.0])])

            hit = cache.get((1, 2))
            self.assertIsNotNone(hit)
            hit[0].offset = 999
            hit[0].keys = mx.array([99.0, 99.0, 99.0], dtype=mx.float32)

            refetched = cache.get((1, 2))
            self.assertEqual(refetched[0].offset, 3)
            self.assertEqual(refetched[0].keys.tolist(), [1.0, 2.0, 3.0])

            cache.put((5, 6), [_FakeLayer([7.0, 8.0, 9.0])])
            self.assertIsNone(cache.get((3, 4)))
            self.assertIsNotNone(cache.get((1, 2)))

            fake_now[0] += 61.0
            self.assertIsNone(cache.get((1, 2)))
            self.assertGreaterEqual(cache.stats()["evictions"], 2)

    def test_memory_cap_evicts_oldest_and_skips_oversized_entry(self):
        cache = PrefixKVCache(max_entries=10, max_memory_mb=0.003, ttl_seconds=60.0)
        cache.put((1,), [_FakeLayer([1.0] * 256)])
        cache.put((2,), [_FakeLayer([2.0] * 256)])
        self.assertEqual(cache.stats()["entries"], 1)
        self.assertIsNone(cache.get((1,)))
        self.assertIsNotNone(cache.get((2,)))

        cache.put((3,), [_FakeLayer([3.0] * 1024)])
        self.assertIsNone(cache.get((3,)))

    def test_concurrent_reads_writes_and_clear_are_thread_safe(self):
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

        self.assertEqual(errors, [])


class TestLocalEngineLoop(unittest.TestCase):
    def _build_engine(self, scripted_next_ids: list[int]) -> tuple[LocalEngine, _FakeModel]:
        model = _FakeModel(scripted_next_ids)
        tokenizer = _FakeTokenizer()
        with patch("app.services.engine.load", return_value=(model, tokenizer)):
            engine = LocalEngine(model_id="stub-model")
        return engine, model

    def test_decode_loop_skips_redundant_final_forward_pass_and_emits_itl(self):
        engine, model = self._build_engine([1, 2, 3])
        with patch("app.services.engine.make_prompt_cache", side_effect=lambda _m: [_FakeLayer([0.0])]):
            events = list(
                engine.stream_generate(
                    messages=[{"role": "user", "content": "hi"}],
                    max_tokens=2,
                    temperature=0.0,
                    use_prefix_cache=False,
                )
            )

        token_events = [e for e in events if e["finish_reason"] is None]
        done = events[-1]
        self.assertEqual([e["text"] for e in token_events], ["Hi", " there"])
        self.assertEqual(token_events[0]["itl_ms"], 0.0)
        self.assertGreaterEqual(token_events[1]["itl_ms"], 0.0)
        self.assertEqual(done["finish_reason"], "length")
        self.assertIn("tpot_ms", done["stats"])
        self.assertIn("p95_itl_ms", done["stats"])
        # 1 prefill call + 1 decode step (step 1 skips redundant forward pass) = 2 calls
        self.assertEqual(len(model.call_shapes), 2)

    def test_decode_loop_stops_on_eos_and_reuses_prefix_cache_without_mutation(self):
        # Calls: [0]=prefix prefill, [1]=suffix prefill -> 1, [2]=decode -> 99 (EOS),
        # then on cache HIT: [3]=suffix prefill -> 1, [4]=decode -> 99 (EOS)
        engine, model = self._build_engine([0, 1, 99, 1, 99])
        msgs = [
            {"role": "system", "content": "You are a concise helper."},
            {"role": "user", "content": "Say hi"},
        ]
        with patch("app.services.engine.make_prompt_cache", side_effect=lambda _m: [_FakeLayer([0.0])]):
            first = engine.generate(msgs, max_tokens=10, temperature=0.0, use_prefix_cache=True)
            second = engine.generate(msgs, max_tokens=10, temperature=0.0, use_prefix_cache=True)

        self.assertEqual(first["finish_reason"], "stop")
        self.assertEqual(first["text"], "Hi")
        self.assertEqual(first["text"], second["text"])
        self.assertFalse(first["stats"]["prefix_cache_hit"])
        self.assertTrue(second["stats"]["prefix_cache_hit"])
        self.assertGreater(second["stats"]["cached_prefix_tokens"], 0)
        self.assertEqual(engine.prefix_cache.stats()["hits"], 1)
        self.assertEqual(len(model.call_shapes), 5)

    def test_decode_loop_honors_cooperative_cancellation_immediately(self):
        engine, _ = self._build_engine([1, 2, 3])
        cancel_event = threading.Event()
        with patch("app.services.engine.make_prompt_cache", side_effect=lambda _m: [_FakeLayer([0.0])]):
            gen = engine.stream_generate(
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=10,
                temperature=0.0,
                use_prefix_cache=False,
                cancel_event=cancel_event,
            )
            first_tok = next(gen)
            self.assertEqual(first_tok["text"], "Hi")
            cancel_event.set()
            remaining = list(gen)

        self.assertEqual(remaining[-1]["finish_reason"], "cancelled")
        self.assertEqual(remaining[-1]["stats"]["decode_tokens"], 1)


class TestMetricsService(unittest.TestCase):
    def test_rolling_window_caps_at_50_entries(self):
        svc = MetricsService()
        for i in range(75):
            svc.record({"ttft_ms": float(i + 1), "decode_tps": 40.0, "decode_tokens": 10})
        snap = svc.snapshot("test-model", {}, {})
        self.assertEqual(snap["total_requests"], 75)
        self.assertEqual(snap["total_tokens_generated"], 750)
        self.assertEqual(snap["avg_ttft_ms"], 50.5)
        self.assertEqual(snap["avg_decode_tps"], 40.0)


class TestSchedulerAndAPI(unittest.TestCase):
    def _make_app(
        self,
        token_delay_s: float = 0.0,
        max_queue_size: int = 2,
        fail_with: str | None = None,
    ):
        engine = _StubEngine(token_delay_s=token_delay_s, fail_with=fail_with)
        scheduler = InferenceScheduler(engine=engine, max_queue_size=max_queue_size)
        metrics = MetricsService()

        app = FastAPI()
        app.state.engine = engine
        app.state.scheduler = scheduler
        app.state.metrics = metrics
        app.include_router(system_router)
        app.include_router(chat_router)
        return app, scheduler

    def test_system_and_chat_endpoints_json_and_sse_include_itl(self):
        app, scheduler = self._make_app()
        try:
            with TestClient(app) as client:
                self.assertEqual(client.get("/").status_code, 200)
                self.assertEqual(client.get("/health").status_code, 200)
                self.assertEqual(client.get("/v1/models").json()["object"], "list")

                res = client.post(
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "Hi"}], "stream": False},
                )
                self.assertEqual(res.status_code, 200)
                body = res.json()
                self.assertEqual(body["choices"][0]["message"]["content"], "Hello from local mlx!")
                self.assertEqual(body["choices"][0]["finish_reason"], "stop")
                self.assertIn("tpot_ms", body["stats"])
                self.assertIn("p95_itl_ms", body["stats"])

                with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "Hi"}], "stream": True},
                ) as sres:
                    self.assertEqual(sres.status_code, 200)
                    self.assertIn("text/event-stream", sres.headers["content-type"])
                    lines = [ln for ln in sres.iter_lines() if ln.startswith("data: ")]
                self.assertEqual(lines[-1], "data: [DONE]")
                first_chunk = json.loads(lines[0][6:])
                second_chunk = json.loads(lines[1][6:])
                self.assertEqual(first_chunk["choices"][0]["delta"]["content"], "Hello")
                self.assertEqual(first_chunk["itl_ms"], 0.0)
                self.assertEqual(second_chunk["itl_ms"], 12.5)
                self.assertEqual(len(first_chunk["top_candidates"]), 1)

                m = client.get("/metrics").json()
                self.assertEqual(m["total_requests"], 2)
                self.assertEqual(client.post("/cache/clear").json(), {"status": "cleared"})
        finally:
            scheduler.shutdown()

    def test_api_returns_422_on_invalid_payload(self):
        app, scheduler = self._make_app()
        try:
            with TestClient(app) as client:
                res = client.post(
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "   "}]},
                )
                self.assertEqual(res.status_code, 422)
        finally:
            scheduler.shutdown()

    def test_api_returns_500_on_engine_failure_and_sse_error_event(self):
        app, scheduler = self._make_app(fail_with="simulated GPU fault")
        try:
            with self.assertLogs("sasta_ollama.scheduler", level="ERROR"):
                with TestClient(app) as client:
                    res = client.post(
                        "/v1/chat/completions",
                        json={"messages": [{"role": "user", "content": "Hi"}], "stream": False},
                    )
                    self.assertEqual(res.status_code, 500)
                    self.assertIn("simulated GPU fault", res.json()["detail"])

                    with client.stream(
                        "POST",
                        "/v1/chat/completions",
                        json={"messages": [{"role": "user", "content": "Hi"}], "stream": True},
                    ) as sres:
                        lines = [ln for ln in sres.iter_lines() if ln.startswith("data: ")]
                    self.assertIn("simulated GPU fault", lines[0])
        finally:
            scheduler.shutdown()

    def test_scheduler_enforces_429_backpressure_and_cancellation(self):
        engine = _StubEngine(token_delay_s=0.05)
        scheduler = InferenceScheduler(engine=engine, max_queue_size=1)
        loop = asyncio.new_event_loop()
        try:
            params = {"messages": [{"role": "user", "content": "slow"}], "max_tokens": 5}
            _, c1 = scheduler.submit(params, loop)
            time.sleep(0.02)
            _, c2 = scheduler.submit(params, loop)
            with self.assertRaises(QueueFullError):
                scheduler.submit(params, loop)

            c1.set()
            c2.set()
            time.sleep(0.15)

            st = scheduler.stats()
            self.assertEqual(st["rejected_429"], 1)
            self.assertEqual(st["cancelled"], 2)
            self.assertEqual(st["in_flight"], 0)
            self.assertEqual(st["queue_depth"], 0)
        finally:
            scheduler.shutdown()
            loop.close()


if __name__ == "__main__":
    unittest.main()
