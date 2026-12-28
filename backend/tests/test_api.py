import asyncio
import dataclasses
import json
import logging
import signal
import socket
import subprocess
import sys
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api.chat import EventReader, make_emit
from app.api.middleware import BodySizeLimitMiddleware, RequestContextMiddleware
from app.api.sse import sse_error
from app.config import settings
from app.main import create_app, exit_if_port_taken
from app.services.model_host import MODEL_LOAD_FAILED
from app.services.scheduler import INFERENCE_FAILED
from tests.fakes import FakeModel, FakeTokenizer
from tests.helpers import WAIT_S, make_engine, wait_until

CHAT = {"messages": [{"role": "user", "content": "Hi"}]}
URL = "/v1/chat/completions"


class CountingTokenizer(FakeTokenizer):
    def __init__(self) -> None:
        super().__init__()
        self.encode_calls = 0

    def encode(self, text: str) -> list[int]:
        self.encode_calls += 1
        return super().encode(text)


def make_client(model=None, **overrides):
    config = dataclasses.replace(settings, **{"max_batch": 2, "max_queue": 2, **overrides})
    model = model or FakeModel()
    app = create_app(lambda config: make_engine(model), config)
    return TestClient(app), app


def ready(client: TestClient) -> None:
    for _ in range(500):
        if client.get("/health").json()["model_loaded"]:
            return
        threading.Event().wait(0.01)
    raise AssertionError("model did not load")


@pytest.fixture
def client():
    api, _ = make_client()
    with api:
        ready(api)
        yield api


def data_lines(response) -> list[str]:
    return [line for line in response.iter_lines() if line.startswith("data: ")]


def stream_chunks(client, payload) -> tuple[list[dict], list[str]]:
    with client.stream("POST", URL, json={**CHAT, "stream": True, **payload}) as response:
        lines = data_lines(response)
    return [json.loads(line[6:]) for line in lines[:-1]], lines


def test_non_stream_shape_and_usage(client):
    body = client.post(URL, json={**CHAT, "max_tokens": 6, "temperature": 0}).json()
    assert body["object"] == "chat.completion"
    assert body["id"].startswith("chatcmpl-")
    assert body["model"] == settings.model_id
    assert isinstance(body["created"], int)
    choice = body["choices"][0]
    assert choice["index"] == 0
    assert choice["finish_reason"] == "length"
    assert choice["message"]["role"] == "assistant"
    assert len(choice["message"]["content"]) == 6
    usage = body["usage"]
    assert usage["completion_tokens"] == 6
    assert usage["total_tokens"] == usage["prompt_tokens"] + 6
    assert usage["prompt_tokens"] > 0
    assert "sasta" not in body


def test_stream_chunk_sequence(client):
    chunks, lines = stream_chunks(client, {"max_tokens": 5, "temperature": 0})
    assert lines[-1] == "data: [DONE]"
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert chunks[0]["choices"][0]["finish_reason"] is None
    middle = chunks[1:-1]
    assert middle
    assert all(c["choices"][0]["delta"]["content"] for c in middle)
    assert chunks[-1]["choices"][0]["delta"] == {}
    assert chunks[-1]["choices"][0]["finish_reason"] == "length"
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert all("usage" not in c and "sasta" not in c for c in chunks)


def test_stream_usage_chunk_only_with_include_usage(client):
    payload = {"max_tokens": 4, "temperature": 0, "stream_options": {"include_usage": True}}
    chunks, lines = stream_chunks(client, payload)
    assert lines[-1] == "data: [DONE]"
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"]["completion_tokens"] == 4
    assert chunks[-2]["choices"][0]["finish_reason"] == "length"


def test_stream_text_equals_non_stream_text(client):
    payload = {"max_tokens": 8, "temperature": 0}
    text = client.post(URL, json={**CHAT, **payload}).json()["choices"][0]["message"]["content"]
    chunks, _ = stream_chunks(client, payload)
    joined = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert joined == text


def test_debug_adds_sasta_only_when_asked(client):
    body = client.post(URL, json={**CHAT, "max_tokens": 3, "debug": True}).json()
    assert body["sasta"]["decode_tokens"] == 3

    chunks, _ = stream_chunks(client, {"max_tokens": 3, "debug": True})
    first = chunks[1]["sasta"]
    assert first["step"] == 0
    assert first["batch_size"] >= 1
    assert len(first["top5"]) == 5
    assert set(first["top5"][0]) == {"token", "p"}
    assert chunks[-1]["sasta"]["stats"]["decode_tokens"] == 3


def test_stop_param_string_and_list(client):
    base = {**CHAT, "max_tokens": 10, "temperature": 0}
    full = client.post(URL, json=base).json()["choices"][0]["message"]["content"]
    stop = full[3]
    for value in (stop, [stop]):
        body = client.post(URL, json={**base, "stop": value}).json()
        assert body["choices"][0]["finish_reason"] == "stop"
        assert body["choices"][0]["message"]["content"] == full[: full.index(stop)]
    too_many = client.post(URL, json={**base, "stop": list("abcde")})
    assert too_many.status_code == 400


def test_max_completion_tokens_wins_and_parts_content_works(client):
    payload = {
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
        "max_tokens": 5,
        "max_completion_tokens": 2,
    }
    body = client.post(URL, json=payload).json()
    assert body["usage"]["completion_tokens"] == 2


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("response_format", {"type": "json_object"}),
        ("response_format", {"type": "json_schema", "json_schema": {"name": "out"}}),
        ("tools", [{"type": "function", "function": {"name": "get_weather"}}]),
        ("tool_choice", "auto"),
        ("tool_choice", "required"),
        ("tool_choice", {"type": "function", "function": {"name": "get_weather"}}),
        ("functions", [{"name": "get_weather"}]),
        ("function_call", "auto"),
        ("function_call", {"name": "get_weather"}),
        ("logprobs", True),
        ("top_logprobs", 0),
        ("top_logprobs", 3),
        ("logit_bias", {"42": 1.0}),
        ("presence_penalty", 0.5),
        ("presence_penalty", -0.5),
        ("frequency_penalty", 0.5),
        ("frequency_penalty", -0.5),
        ("seed", 0),
        ("seed", 42),
    ],
)
def test_unsupported_fields_are_rejected_with_400(client, field, value):
    response = client.post(URL, json={**CHAT, "max_tokens": 2, field: value})
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == field
    assert error["code"] == "unsupported_parameter"
    assert field in error["message"]
    assert "not supported" in error["message"].lower()


def test_unsupported_field_is_rejected_before_tokenizing():
    api, tokenizer, _ = counting_client()
    with api:
        ready(api)
        response = api.post(URL, json={**CHAT, "seed": 7})
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "unsupported_parameter"
        assert tokenizer.encode_calls == 0


def test_harmless_and_noop_fields_are_accepted(client):
    noop = {
        **CHAT,
        "max_tokens": 2,
        "user": "u1",
        "metadata": {"source": "test"},
        "store": False,
        "service_tier": "auto",
        "parallel_tool_calls": True,
        "response_format": {"type": "text"},
        "tools": [],
        "tool_choice": "none",
        "functions": [],
        "function_call": "none",
        "logprobs": False,
        "top_logprobs": None,
        "logit_bias": {},
        "presence_penalty": 0,
        "frequency_penalty": 0.0,
        "seed": None,
    }
    assert client.post(URL, json=noop).status_code == 200

    all_null = dict.fromkeys(
        [
            "response_format",
            "tools",
            "tool_choice",
            "functions",
            "function_call",
            "logprobs",
            "top_logprobs",
            "logit_bias",
            "presence_penalty",
            "frequency_penalty",
            "seed",
        ]
    )
    assert client.post(URL, json={**CHAT, "max_tokens": 2, **all_null}).status_code == 200


def test_tool_messages_and_assistant_tool_calls_are_rejected(client):
    cases = [
        (
            [
                {"role": "user", "content": "hi"},
                {"role": "tool", "content": "42", "tool_call_id": "c1"},
            ],
            "messages.1",
        ),
        (
            [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "f", "arguments": "{}"},
                        }
                    ],
                },
            ],
            "messages.1",
        ),
        (
            [{"role": "assistant", "content": "calling", "tool_calls": [{"id": "c1"}]}],
            "messages.0",
        ),
    ]
    for messages, expected_param in cases:
        response = client.post(URL, json={"messages": messages, "max_tokens": 2})
        assert response.status_code == 400
        error = response.json()["error"]
        assert error["type"] == "invalid_request_error"
        assert error["param"] == expected_param
        assert error["code"] == "unsupported_parameter"
        assert "tool" in error["message"].lower()
        assert "not supported" in error["message"].lower()

    null_assistant = client.post(URL, json={"messages": [{"role": "assistant", "content": None}]})
    assert null_assistant.status_code == 400
    null_error = null_assistant.json()["error"]
    assert null_error["type"] == "invalid_request_error"
    assert null_error["code"] is None

    ok_assistant = client.post(
        URL,
        json={
            "messages": [{"role": "assistant", "content": "hi", "tool_calls": None}],
            "max_tokens": 2,
        },
    )
    assert ok_assistant.status_code == 200


def test_bad_requests_are_400_in_openai_shape(client):
    n2 = client.post(URL, json={**CHAT, "n": 2})
    assert n2.status_code == 400
    assert n2.json()["error"]["param"] == "n"
    model = client.post(URL, json={**CHAT, "model": "gpt-4"})
    assert model.status_code == 404
    assert model.json()["error"]["code"] == "model_not_found"
    assert model.json()["error"]["param"] == "model"
    assert "unknown model" in model.json()["error"]["message"]
    assert client.post(URL, json={**CHAT, "model": settings.model_id}).status_code == 200
    long = client.post(URL, json={"messages": [{"role": "user", "content": "x" * 9000}]})
    assert long.status_code == 400
    assert long.json()["error"]["code"] == "context_length_exceeded"


def test_validation_error_uses_openai_shape(client):
    response = client.post(URL, json={"messages": [{"role": "user", "content": "  "}]})
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "messages.0.content"
    assert error["message"]
    assert client.get("/nope").json()["error"]["type"] == "invalid_request_error"


def test_full_queue_is_429_with_retry_after():
    model = FakeModel()
    model.gate = threading.Event()
    api, app = make_client(model, max_queue=1)
    try:
        with api:
            ready(api)
            scheduler = app.state.host.scheduler
            results = []

            def post():
                results.append(api.post(URL, json={**CHAT, "max_tokens": 2}))

            threads = [threading.Thread(target=post)]
            threads[0].start()
            wait_until(lambda: scheduler.stats()["prefilling"], "a prefill")
            threads.append(threading.Thread(target=post))
            threads[1].start()
            wait_until(lambda: scheduler.stats()["waiting"] >= 1, "a waiting request")

            rejected = api.post(URL, json=CHAT)
            assert rejected.status_code == 429
            assert rejected.headers["retry-after"] == "2"
            assert rejected.json()["error"]["type"] == "rate_limit_error"

            model.gate.set()
            for thread in threads:
                thread.join(timeout=10)
            assert [r.status_code for r in results] == [200, 200]
    finally:
        model.gate.set()


def test_engine_failure_is_500_then_sse_error_event():
    model = FakeModel()
    api, _ = make_client(model)
    with api:
        ready(api)
        model.fail_decode_calls = 1
        response = api.post(URL, json=CHAT)
        assert response.status_code == 500
        assert response.json()["error"]["message"] == INFERENCE_FAILED
        assert response.json()["error"]["code"] == "inference_failed"

        model.fail_decode_calls = 1
        with api.stream("POST", URL, json={**CHAT, "stream": True}) as response:
            lines = data_lines(response)
        error = json.loads(lines[-2][6:])["error"]
        assert error == {
            "message": INFERENCE_FAILED,
            "type": "server_error",
            "param": None,
            "code": "inference_failed",
        }
        assert lines[-1] == "data: [DONE]"


def test_shared_secret():
    api, _ = make_client(shared_secret="s3cret")
    with api:
        ready(api)
        assert api.get("/health").status_code == 200
        for headers in ({}, {"X-Shared-Secret": "wrong"}):
            response = api.post(URL, json=CHAT, headers=headers)
            assert response.status_code == 401
            assert response.json()["error"]["type"] == "authentication_error"
            assert api.get("/v1/models", headers=headers).status_code == 401
        ok = api.post(URL, json={**CHAT, "max_tokens": 2}, headers={"X-Shared-Secret": "s3cret"})
        assert ok.status_code == 200


def test_loading_state_gives_503_then_works():
    release = threading.Event()

    def slow_loader(config):
        release.wait(timeout=10)
        return make_engine(FakeModel())

    config = settings
    api = TestClient(create_app(slow_loader, config))
    try:
        with api:
            health = api.get("/health").json()
            assert health["model_loaded"] is False
            assert health["status"] == "loading"
            response = api.post(URL, json=CHAT)
            assert response.status_code == 503
            assert response.headers["retry-after"] == "5"
            assert response.json()["error"]["type"] == "server_error"
            release.set()
            ready(api)
            assert api.get("/health").json()["status"] == "ok"
            assert api.post(URL, json={**CHAT, "max_tokens": 2}).status_code == 200
    finally:
        release.set()


def test_failed_load_reports_error():
    def broken_loader(config):
        raise RuntimeError("no weights")

    with TestClient(create_app(broken_loader)) as api:
        for _ in range(500):
            health = api.get("/health").json()
            if health["status"] == "error":
                break
            threading.Event().wait(0.01)
        assert health["status"] == "error"
        assert health["error"] == MODEL_LOAD_FAILED
        response = api.post(URL, json=CHAT)
        assert response.status_code == 503
        assert response.json()["error"]["message"] == MODEL_LOAD_FAILED


def test_request_id_is_echoed(client):
    response = client.post(URL, json={**CHAT, "max_tokens": 2}, headers={"X-Request-Id": "abc-1"})
    assert response.headers["X-Request-Id"] == "abc-1"
    assert client.get("/health").headers["X-Request-Id"].startswith("req_")


def test_system_routes(client):
    client.post(URL, json={**CHAT, "max_tokens": 3})
    health = client.get("/health").json()
    assert health == {
        "status": "ok",
        "model_loaded": True,
        "model": settings.model_id,
        "active": 0,
        "waiting": 0,
    }
    models = client.get("/v1/models").json()
    assert models["object"] == "list"
    assert models["data"][0]["id"] == settings.model_id
    assert models["data"][0]["owned_by"] == "sasta-ollama"

    stats = client.get("/v1/stats").json()
    assert stats["max_batch"] == 2
    assert stats["totals"]["completed"] == 1
    assert stats["totals"]["tokens_generated"] == 3
    assert {"rows", "prefix_cache", "batching", "avg_ttft_ms", "memory_gb"} <= stats.keys()
    assert client.post("/v1/cache/clear").json() == {"status": "cleared"}

    metrics = client.get("/metrics")
    assert metrics.headers["content-type"].startswith("text/plain")
    text = metrics.text
    assert 'sasta_requests_total{status="ok"} 1' in text
    assert "sasta_tokens_generated_total 3" in text
    assert 'sasta_ttft_seconds_bucket{le="+Inf"} 1' in text
    assert "sasta_ttft_seconds_count 1" in text
    assert "sasta_memory_bytes" in text
    assert "sasta_active_requests 0" in text


def test_sse_access_log_is_written_after_the_stream(client, caplog):
    with caplog.at_level(logging.INFO, logger="sasta_ollama.access"):
        stream_chunks(client, {"max_tokens": 3})
    fields = [r.fields for r in caplog.records if r.name == "sasta_ollama.access"]
    assert fields[-1]["path"] == URL
    assert fields[-1]["status"] == 200


def counting_client(**overrides):
    tokenizer = CountingTokenizer()
    model = FakeModel()

    def loader(config):
        engine = make_engine(model)
        engine.tokenizer = tokenizer
        return engine

    config = dataclasses.replace(settings, **{"max_queue": 1, **overrides})
    return TestClient(create_app(loader, config)), tokenizer, model


def test_oversized_or_too_many_messages_are_400_before_tokenizing():
    api, tokenizer, _ = counting_client(max_messages=2, max_message_chars=10)
    with api:
        ready(api)
        long = api.post(URL, json={"messages": [{"role": "user", "content": "x" * 11}]})
        assert long.status_code == 400
        assert long.json()["error"]["param"] == "messages.0.content"
        many = api.post(URL, json={"messages": [{"role": "user", "content": "hi"}] * 3})
        assert many.status_code == 400
        assert many.json()["error"]["param"] == "messages"
        assert tokenizer.encode_calls == 0
        assert api.post(URL, json={**CHAT, "max_tokens": 2}).status_code == 200
        assert tokenizer.encode_calls > 0


class SlowTokenizer(FakeTokenizer):
    def __init__(self) -> None:
        super().__init__()
        self.busy = threading.Event()
        self.release = threading.Event()

    def encode(self, text: str) -> list[int]:
        self.busy.set()
        self.release.wait(timeout=WAIT_S)
        self.busy.clear()
        return super().encode(text)


def test_the_server_answers_others_while_it_tokenizes_a_prompt():
    tokenizer = SlowTokenizer()

    def loader(config):
        engine = make_engine()
        engine.tokenizer = tokenizer
        return engine

    api = TestClient(create_app(loader))
    with api:
        ready(api)
        slow = threading.Thread(target=lambda: api.post(URL, json={**CHAT, "max_tokens": 2}))
        slow.start()
        assert tokenizer.busy.wait(timeout=WAIT_S)
        assert api.get("/health").status_code == 200
        assert tokenizer.busy.is_set(), "/health had to wait for the tokenizer"
        tokenizer.release.set()
        slow.join(timeout=WAIT_S)


def test_full_queue_is_refused_without_tokenizing():
    api, tokenizer, model = counting_client()
    model.gate = threading.Event()
    try:
        with api:
            ready(api)
            scheduler = api.app.state.host.scheduler
            threads = [
                threading.Thread(target=lambda: api.post(URL, json={**CHAT, "max_tokens": 2}))
                for _ in range(2)
            ]
            threads[0].start()
            wait_until(lambda: scheduler.stats()["prefilling"], "a prefill")
            threads[1].start()
            wait_until(lambda: scheduler.stats()["waiting"] >= 1, "a waiting request")

            calls_before = tokenizer.encode_calls
            rejected = api.post(URL, json=CHAT)
            assert rejected.status_code == 429
            assert rejected.headers["retry-after"] == "2"
            assert tokenizer.encode_calls == calls_before
            model.gate.set()
            for thread in threads:
                thread.join(timeout=10)
    finally:
        model.gate.set()


def test_submit_after_shutdown_is_503():
    api, app = make_client()
    with api:
        ready(api)
        app.state.host.scheduler.shutdown()
        response = api.post(URL, json=CHAT)
    assert response.status_code == 503
    assert response.json()["error"]["message"] == "server shutting down"


def test_non_stream_request_in_flight_at_shutdown_is_503():
    model = FakeModel()
    model.delay_s = 0.003
    api, app = make_client(model)
    with api:
        ready(api)
        scheduler = app.state.host.scheduler
        result = {}

        def post():
            result["response"] = api.post(URL, json={**CHAT, "max_tokens": 5000})

        thread = threading.Thread(target=post)
        thread.start()
        wait_until(lambda: scheduler.stats()["active"] >= 1, "an active request")
        scheduler.shutdown()
        thread.join(timeout=10)
    response = result["response"]
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "shutting_down"


SERVE_FAKE = """
import dataclasses, sys
from app.config import settings
from app.main import create_app, serve
from tests.fakes import FakeModel
from tests.helpers import make_engine

model = FakeModel()
model.delay_s = 0.01
config = dataclasses.replace(settings, port=int(sys.argv[1]), host="127.0.0.1", shared_secret="")
serve(create_app(lambda c: make_engine(model), config), config)
"""


def test_stop_signal_ends_a_running_stream_with_shutting_down():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    backend = __file__.rsplit("/tests/", 1)[0]
    command = [sys.executable, "-c", SERVE_FAKE, str(port)]
    server = subprocess.Popen(command, cwd=backend, stderr=subprocess.DEVNULL)
    try:

        def loaded():
            try:
                return httpx.get(f"{base}/health").json()["model_loaded"]
            except httpx.TransportError:
                return False

        wait_until(loaded, "the server to start")
        lines = []
        body = {**CHAT, "max_tokens": 300, "stream": True}
        with httpx.stream("POST", base + URL, json=body, timeout=30) as response:
            for line in response.iter_lines():
                if line:
                    lines.append(line)
                if len(lines) == 5:
                    server.send_signal(signal.SIGINT)
        server.wait(timeout=10)
    finally:
        server.kill()
    assert lines[-1] == "data: [DONE]"
    assert json.loads(lines[-2][5:])["error"]["code"] == "shutting_down"


def test_emit_after_the_event_loop_closed_drops_the_event():
    loop = asyncio.new_event_loop()
    queue: asyncio.Queue = asyncio.Queue()
    loop.close()
    make_emit(loop, queue)("late event")
    assert queue.empty()


class GoneClient:
    async def is_disconnected(self) -> bool:
        return True


def test_disconnect_is_noticed_while_events_keep_arriving():
    async def scenario():
        queue: asyncio.Queue = asyncio.Queue()
        cancel = threading.Event()
        reader = EventReader(queue, GoneClient(), cancel)
        started = time.monotonic()

        async def feed():
            while True:
                queue.put_nowait("token")
                await asyncio.sleep(0.01)

        feeder = asyncio.create_task(feed())
        try:
            while await reader.next_events() is not None:
                assert time.monotonic() - started < 2.0, "disconnect never noticed"
        finally:
            feeder.cancel()
        return cancel.is_set()

    assert asyncio.run(scenario())


def test_reader_returns_everything_already_queued_at_once():
    async def scenario():
        queue: asyncio.Queue = asyncio.Queue()
        for name in ("a", "b", "c"):
            queue.put_nowait(name)
        reader = EventReader(queue, NeverGoneClient(), threading.Event())
        first = await reader.next_events()
        queue.put_nowait("d")
        return first, await reader.next_events()

    assert asyncio.run(scenario()) == (["a", "b", "c"], ["d"])


class NeverGoneClient:
    async def is_disconnected(self) -> bool:
        return False


def test_fast_path_refusal_counts_rejected_429():
    api, tokenizer, model = counting_client()
    model.gate = threading.Event()
    try:
        with api:
            ready(api)
            scheduler = api.app.state.host.scheduler
            threads = [
                threading.Thread(target=lambda: api.post(URL, json={**CHAT, "max_tokens": 2}))
                for _ in range(2)
            ]
            threads[0].start()
            wait_until(lambda: scheduler.stats()["prefilling"], "a prefill")
            threads[1].start()
            wait_until(lambda: scheduler.stats()["waiting"] >= 1, "a waiting request")
            assert api.post(URL, json=CHAT).status_code == 429
            assert scheduler.stats()["totals"]["rejected_429"] == 1
            model.gate.set()
            for thread in threads:
                thread.join(timeout=10)
    finally:
        model.gate.set()


def test_shutdown_is_503_without_tokenizing():
    api, tokenizer, _ = counting_client()
    with api:
        ready(api)
        api.app.state.host.scheduler.shutdown()
        calls_before = tokenizer.encode_calls
        response = api.post(URL, json=CHAT)
        assert response.status_code == 503
        assert tokenizer.encode_calls == calls_before


def test_prefix_length_is_not_computed_when_prefix_cache_is_off():
    api, tokenizer, _ = counting_client()
    with api:
        ready(api)
        body = {"messages": [{"role": "system", "content": "be brief"}, CHAT["messages"][0]]}
        api.post(URL, json={**body, "max_tokens": 2, "use_prefix_cache": True})
        with_cache = tokenizer.encode_calls
        tokenizer.encode_calls = 0
        api.post(URL, json={**body, "max_tokens": 2, "use_prefix_cache": False})
        assert tokenizer.encode_calls == with_cache - 1


def test_bad_text_parts_are_400_with_the_message_param(client):
    cases = [
        ([{"type": "text", "text": 123}], "string"),
        ([{"type": "text", "text": None}], "string"),
        ([{"type": "image_url", "image_url": {"url": "http://x"}}], "only text"),
    ]
    for content, expected in cases:
        response = client.post(URL, json={"messages": [{"role": "user", "content": content}]})
        assert response.status_code == 400
        error = response.json()["error"]
        assert error["param"] == "messages.0.content"
        assert expected in error["message"]


def test_developer_role_is_accepted_as_system(client):
    messages = [{"role": "developer", "content": "be brief"}, CHAT["messages"][0]]
    response = client.post(URL, json={"messages": messages, "max_tokens": 2})
    assert response.status_code == 200


def test_explicit_nulls_use_the_defaults(client):
    nulls = dict.fromkeys(
        ["temperature", "top_p", "top_k", "stream", "n", "stop", "stream_options"]
    )
    response = client.post(URL, json={**CHAT, "max_tokens": 2, **nulls})
    assert response.status_code == 200
    assert response.json()["object"] == "chat.completion"


def test_max_tokens_above_the_old_cap_is_accepted(client):
    response = client.post(URL, json={**CHAT, "max_tokens": 5000})
    assert response.status_code == 200


def test_bearer_secret_is_accepted_and_wrong_one_is_not():
    api, _ = make_client(shared_secret="s3cret")
    with api:
        ready(api)
        body = {**CHAT, "max_tokens": 2}
        ok = api.post(URL, json=body, headers={"Authorization": "Bearer s3cret"})
        assert ok.status_code == 200
        bad = api.post(URL, json=body, headers={"Authorization": "Bearer nope"})
        assert bad.status_code == 401
        assert api.post(URL, json=body, headers={"Authorization": "s3cret"}).status_code == 401


def test_get_model_by_id_and_unknown_id_is_404(client):
    found = client.get(f"/v1/models/{settings.model_id}")
    assert found.status_code == 200
    assert found.json()["id"] == settings.model_id
    missing = client.get("/v1/models/gpt-4")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "model_not_found"
    assert missing.json()["error"]["type"] == "invalid_request_error"


def test_malformed_json_has_no_param(client):
    response = client.post(URL, content=b"{not json", headers={"Content-Type": "application/json"})
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["param"] is None
    assert error["message"] == "Request body is not valid JSON"


def test_sse_error_has_the_full_error_body():
    payload = json.loads(sse_error("boom")[len("data: ") :])
    assert payload == {
        "error": {"message": "boom", "type": "server_error", "param": None, "code": None}
    }


def test_metrics_needs_the_secret_but_health_does_not():
    api, _ = make_client(shared_secret="s3cret")
    with api:
        ready(api)
        assert api.get("/health").status_code == 200
        assert api.get("/metrics").status_code == 401
        assert api.get("/metrics", headers={"Authorization": "Bearer s3cret"}).status_code == 200


def test_error_details_stay_in_the_server_log(caplog):
    def broken_loader(config):
        raise RuntimeError("secret path /tmp/weights")

    with TestClient(create_app(broken_loader)) as api:
        for _ in range(500):
            if api.get("/health").json()["status"] == "error":
                break
            threading.Event().wait(0.01)
        assert "secret path" not in api.get("/health").text
    assert any("secret path" in str(r.exc_info) for r in caplog.records if r.exc_info)


def test_oversized_content_length_is_413_before_reading():
    api, _ = make_client(max_body_bytes=50)
    with api:
        ready(api)
        response = api.post(URL, json={**CHAT, "padding": "x" * 100})
        assert response.status_code == 413
        error = response.json()["error"]
        assert error["code"] == "request_too_large"
        assert error["type"] == "invalid_request_error"


def test_chunked_body_over_the_cap_is_413():
    api, _ = make_client(max_body_bytes=50)
    payload = json.dumps({**CHAT, "padding": "x" * 100}).encode()

    def chunks():
        for start in range(0, len(payload), 16):
            yield payload[start : start + 16]

    with api:
        ready(api)
        response = api.post(URL, content=chunks(), headers={"Content-Type": "application/json"})
        assert "content-length" not in response.request.headers
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "request_too_large"


def run_asgi(app, headers, chunks):
    sent = []
    messages = [
        {"type": "http.request", "body": chunk, "more_body": i < len(chunks) - 1}
        for i, chunk in enumerate(chunks)
    ]

    async def receive():
        return messages.pop(0) if messages else {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": URL, "headers": headers}
    asyncio.run(app(scope, receive, send))
    return sent


async def read_all_then_ok(scope, receive, send):
    while (await receive()).get("more_body"):
        pass
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"ok"})


@pytest.mark.parametrize("value", [b"abc", b"-5", b"1.5", "²".encode("latin-1")])
def test_bad_content_length_is_400(value):
    app = BodySizeLimitMiddleware(read_all_then_ok, max_bytes=50)
    sent = run_asgi(app, [(b"content-length", value)], [b"{}"])
    assert sent[0]["status"] == 400


def test_body_counted_without_content_length_is_413_and_small_one_passes():
    app = BodySizeLimitMiddleware(read_all_then_ok, max_bytes=50)
    assert run_asgi(app, [], [b"x" * 30, b"x" * 30])[0]["status"] == 413
    assert run_asgi(app, [], [b"x" * 20, b"x" * 20])[0]["status"] == 200


def test_streaming_chat_works_under_a_tight_body_cap():
    body = {**CHAT, "stream": True}
    api, _ = make_client(max_body_bytes=len(json.dumps(body)) + 10)
    with api:
        ready(api)
        with api.stream("POST", URL, json=body) as response:
            assert response.status_code == 200
            text = "".join(response.iter_text())
        assert text.rstrip().endswith("data: [DONE]")


def test_cors_headers_are_on_a_500_and_credentials_are_off(monkeypatch):
    api, app = make_client()
    origin = {"Origin": "http://localhost:5173"}
    with api:
        ready(api)

        def boom(*args, **kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(app.state.host.scheduler, "check_admission", boom)
        response = api.post(URL, json=CHAT, headers=origin)
        assert response.status_code == 500
        assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
        assert "access-control-allow-credentials" not in response.headers


def test_exception_after_the_response_started_is_raised_again():
    sent = []

    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        raise RuntimeError("late failure")

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "GET", "path": "/", "headers": []}
    middleware = RequestContextMiddleware(app)
    with pytest.raises(RuntimeError, match="late failure"):
        asyncio.run(middleware(scope, None, send))
    assert [m["status"] for m in sent if m["type"] == "http.response.start"] == [200]


def metric_values(text: str) -> dict[str, float]:
    values = {}
    for line in text.splitlines():
        if line and not line.startswith("#"):
            name, value = line.rsplit(" ", 1)
            values[name] = float(value)
    return values


def test_metrics_answers_200_with_model_loaded_0_while_loading():
    release = threading.Event()

    def slow_loader(config):
        release.wait(timeout=10)
        return make_engine(FakeModel())

    api = TestClient(create_app(slow_loader, settings))
    try:
        with api:
            response = api.get("/metrics")
            assert response.status_code == 200
            values = metric_values(response.text)
            assert values["sasta_model_loaded"] == 0
            assert any(name.startswith("sasta_build_info{") for name in values)
            assert "sasta_active_requests" not in values
            release.set()
            ready(api)
            assert metric_values(api.get("/metrics").text)["sasta_model_loaded"] == 1
    finally:
        release.set()


def test_metrics_still_needs_the_secret_while_loading():
    release = threading.Event()

    def slow_loader(config):
        release.wait(timeout=10)
        return make_engine(FakeModel())

    config = dataclasses.replace(settings, shared_secret="s3cret")
    try:
        with TestClient(create_app(slow_loader, config)) as api:
            assert api.get("/metrics").status_code == 401
            assert api.get("/metrics", headers={"X-Shared-Secret": "s3cret"}).status_code == 200
    finally:
        release.set()


def test_metrics_has_help_and_type_for_every_family(client):
    client.post(URL, json={**CHAT, "max_tokens": 3})
    lines = client.get("/metrics").text.splitlines()
    families = {line.split()[2] for line in lines if line.startswith("# TYPE")}
    helped = {line.split()[2] for line in lines if line.startswith("# HELP")}
    assert families == helped
    for line in lines:
        if not line.startswith("#"):
            name = line.split("{")[0].split(" ")[0]
            base = name.removesuffix("_bucket").removesuffix("_sum").removesuffix("_count")
            assert name in families or base in families, name


def test_new_metrics_gauges_and_build_info(client):
    values = metric_values(client.get("/metrics").text)
    assert values["sasta_model_loaded"] == 1
    assert values["sasta_max_batch"] == 2
    assert values["sasta_queue_limit"] == 2
    assert values["sasta_prefix_cache_entries"] == 0
    assert values["sasta_prefix_cache_bytes"] == 0
    build = [n for n in values if n.startswith("sasta_build_info{")]
    assert len(build) == 1 and 'version="' in build[0] and 'batching="on"' in build[0]
    assert values[build[0]] == 1


def test_inter_token_histogram_counts_gaps_not_first_tokens(client):
    client.post(URL, json={**CHAT, "max_tokens": 5, "temperature": 0})
    values = metric_values(client.get("/metrics").text)
    assert values["sasta_inter_token_seconds_count"] == 4
    assert values['sasta_inter_token_seconds_bucket{le="+Inf"}'] == 4
    assert values["sasta_inter_token_seconds_sum"] >= 0
    assert values["sasta_tokens_generated_total"] == 5


def test_prompt_token_counters_split_prefilled_and_cached(client):
    client.post(URL, json={**CHAT, "max_tokens": 2})
    stats = client.get("/v1/stats").json()["totals"]
    values = metric_values(client.get("/metrics").text)
    assert values["sasta_prompt_tokens_prefilled_total"] == stats["prompt_tokens_prefilled"] > 0
    assert values["sasta_prompt_tokens_cached_total"] == stats["prompt_tokens_cached"]


def test_prefix_cache_metrics_move_on_a_repeated_system_prompt():
    api, _ = make_client()
    system = {"role": "system", "content": "You are a careful assistant. " * 20}
    body = {
        "messages": [system, {"role": "user", "content": "hi"}],
        "max_tokens": 2,
        "temperature": 0,
    }
    with api:
        ready(api)
        for _ in range(2):
            assert api.post(URL, json=body).status_code == 200
        values = metric_values(api.get("/metrics").text)
        cache = api.get("/v1/stats").json()["prefix_cache"]
    assert values["sasta_prefix_cache_misses_total"] == cache["misses"] >= 1
    assert values["sasta_prefix_cache_hits_total"] == cache["hits"] >= 1
    assert values["sasta_prefix_cache_entries"] == cache["entries"] >= 1
    assert values["sasta_prefix_cache_bytes"] > 0
    assert values["sasta_prompt_tokens_cached_total"] > 0


def test_rejected_counter_has_the_queue_full_reason():
    api, tokenizer, model = counting_client()
    model.gate = threading.Event()
    try:
        with api:
            ready(api)
            scheduler = api.app.state.host.scheduler
            threads = [
                threading.Thread(target=lambda: api.post(URL, json={**CHAT, "max_tokens": 2}))
                for _ in range(2)
            ]
            threads[0].start()
            wait_until(lambda: scheduler.stats()["prefilling"], "a prefill")
            threads[1].start()
            wait_until(lambda: scheduler.stats()["waiting"] >= 1, "a waiting request")
            assert api.post(URL, json=CHAT).status_code == 429
            values = metric_values(api.get("/metrics").text)
            assert values['sasta_rejected_requests_total{reason="queue_full"}'] == 1
            assert values['sasta_requests_total{status="rejected"}'] == 1
            assert values["sasta_waiting_requests"] >= 1
            model.gate.set()
            for thread in threads:
                thread.join(timeout=10)
    finally:
        model.gate.set()


def test_a_taken_port_stops_with_a_message_that_says_what_to_do():
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        port = other.getsockname()[1]
        with pytest.raises(SystemExit, match=f"127.0.0.1:{port} .*set PORT in .env"):
            exit_if_port_taken("127.0.0.1", port)
    exit_if_port_taken("127.0.0.1", port)


def test_half_an_emoji_is_400_not_500(client):
    headers = {"Content-Type": "application/json"}
    body = '{"messages": [{"role": "user", "content": "cut \\ud83d"}]}'
    response = client.post(URL, content=body, headers=headers)
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "messages.0.content"

    body = '{"model": "\\ud83d", "messages": [{"role": "user", "content": "Hi"}]}'
    response = client.post(URL, content=body, headers=headers)
    assert response.status_code == 404
