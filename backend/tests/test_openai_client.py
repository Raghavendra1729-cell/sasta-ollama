import dataclasses
import socket
import threading
import time

import openai
import pytest
import uvicorn

from app.config import settings
from app.main import create_app
from tests.fakes import FakeModel
from tests.test_scheduler import make_engine

MESSAGES = [{"role": "user", "content": "Say hello"}]


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def client():
    config = settings
    app = create_app(lambda config: make_engine(FakeModel()), config)
    port = free_port()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_config=None, access_log=False)
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not (server.started and app.state.host.scheduler):
        assert time.monotonic() < deadline, "server did not start"
        time.sleep(0.02)
    yield openai.OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="unused")
    server.should_exit = True
    thread.join(timeout=10)


def test_non_stream(client):
    response = client.chat.completions.create(
        model=settings.model_id, messages=MESSAGES, max_tokens=6, temperature=0
    )
    choice = response.choices[0]
    assert len(choice.message.content) == 6 and choice.finish_reason == "length"
    assert response.usage.completion_tokens == 6
    assert response.usage.total_tokens == response.usage.prompt_tokens + 6


def test_stream_with_usage_matches_non_stream(client):
    kwargs = {"model": settings.model_id, "messages": MESSAGES, "max_tokens": 6, "temperature": 0}
    expected = client.chat.completions.create(**kwargs).choices[0].message.content
    chunks = list(
        client.chat.completions.create(
            **kwargs, stream=True, stream_options={"include_usage": True}
        )
    )
    deltas = [c.choices[0].delta.content or "" for c in chunks if c.choices]
    assert "".join(deltas) == expected
    assert chunks[-1].choices == [] and chunks[-1].usage.completion_tokens == 6


def test_models_retrieve(client):
    model = client.models.retrieve(settings.model_id)
    assert model.id == settings.model_id
    with pytest.raises(openai.NotFoundError):
        client.models.retrieve("no-such-model")


def test_api_key_is_accepted_as_the_shared_secret():
    config = dataclasses.replace(settings, shared_secret="s3cret")
    app = create_app(lambda config: make_engine(FakeModel()), config)
    port = free_port()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_config=None, access_log=False)
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not (server.started and app.state.host.scheduler):
        assert time.monotonic() < deadline, "server did not start"
        time.sleep(0.02)
    try:
        base_url = f"http://127.0.0.1:{port}/v1"
        good = openai.OpenAI(base_url=base_url, api_key="s3cret", max_retries=0)
        reply = good.chat.completions.create(
            model=settings.model_id, messages=MESSAGES, max_tokens=2
        )
        assert reply.choices[0].message.content
        wrong = openai.OpenAI(base_url=base_url, api_key="wrong", max_retries=0)
        with pytest.raises(openai.AuthenticationError):
            wrong.models.list()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
