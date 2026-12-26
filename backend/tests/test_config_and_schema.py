import pytest
from pydantic import ValidationError

from app.config import Settings, _parse_origins
from app.schemas.chat import ChatMessage, ChatRequest


def test_parse_origins_strips_whitespace_and_empty_items():
    parsed = _parse_origins(" http://127.0.0.1:8000 , , http://localhost:5173 ")
    assert parsed == ("http://127.0.0.1:8000", "http://localhost:5173")


def test_from_env_reads_the_environment_when_called(monkeypatch):
    monkeypatch.setenv("MAX_BATCH", "3")
    monkeypatch.setenv("SHARED_SECRET", "abc")
    monkeypatch.setenv("LOG_LEVEL", "debug")
    config = Settings.from_env()
    assert (config.max_batch, config.shared_secret, config.log_level) == (3, "abc", "DEBUG")
    monkeypatch.delenv("MAX_BATCH")
    assert Settings.from_env().max_batch == 8


def test_batching_off_forces_one_row():
    assert Settings(batching="on", max_batch=8).effective_max_batch == 8
    assert Settings(batching="off", max_batch=8).effective_max_batch == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"port": 0},
        {"port": 70000},
        {"max_queue": 0},
        {"max_batch": 0},
        {"max_context_tokens": 0},
        {"batching": "maybe"},
        {"prefix_cache_max_entries": 0},
        {"prefix_cache_max_mb": 0},
        {"prefix_cache_ttl_s": -1},
        {"prefill_chunk_size": 0},
        {"prefill_chunk_busy": 0},
    ],
)
def test_settings_rejects_out_of_range_bounds(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)


@pytest.mark.parametrize(
    "payload",
    [
        {"messages": []},
        {"messages": [{"role": "user", "content": "   "}]},
        {"messages": [{"role": "admin", "content": "hi"}]},
        {"messages": [{"role": "user", "content": "hi"}], "top_p": 0.0},
        {"messages": [{"role": "user", "content": "hi"}], "temperature": 2.5},
        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0},
    ],
)
def test_schema_rejects_invalid_messages_and_sampling_bounds(payload):
    with pytest.raises(ValidationError):
        ChatRequest(**payload)


def test_schema_ignores_unknown_fields():
    req = ChatRequest(
        messages=[{"role": "user", "content": "Hi", "name": "bob"}],
        user="someone",
        n=1,
    )
    assert not hasattr(req, "user")
    assert req.messages[0].content == "Hi"


def test_schema_accepts_valid_boundary_values():
    req = ChatRequest(
        messages=[ChatMessage(role="user", content="Hello")],
        temperature=0.0,
        top_k=0,
        top_p=1.0,
        max_tokens=1,
    )
    assert req.max_tokens == 1
    assert req.temperature == 0.0


def test_top_k_defaults_to_off():
    assert ChatRequest(messages=[{"role": "user", "content": "hi"}]).top_k == 0


def test_secret_is_not_in_repr():
    assert "hunter2" not in repr(Settings(shared_secret="hunter2"))
