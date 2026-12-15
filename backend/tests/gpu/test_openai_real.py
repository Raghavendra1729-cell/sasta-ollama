import socket
import threading
import time

import openai
import pytest
import uvicorn

from app.config import settings
from app.main import create_app

pytestmark = pytest.mark.gpu

MESSAGES = [{"role": "user", "content": "Name one planet."}]


@pytest.fixture(scope="module")
def client():
    app = create_app()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_config=None, access_log=False)
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 300
    while not (server.started and app.state.host.scheduler):
        assert not app.state.host.error, app.state.host.error
        assert time.monotonic() < deadline, "model did not load"
        time.sleep(0.2)
    yield openai.OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="unused", timeout=120)
    server.should_exit = True
    thread.join(timeout=30)


def test_non_stream(client):
    response = client.chat.completions.create(
        model=settings.model_id, messages=MESSAGES, max_tokens=16, temperature=0
    )
    assert response.choices[0].message.content.strip()
    assert response.choices[0].finish_reason in ("stop", "length")
    assert response.usage.completion_tokens >= 1


def test_stream_matches_non_stream(client):
    kwargs = {"model": settings.model_id, "messages": MESSAGES, "max_tokens": 16, "temperature": 0}
    expected = client.chat.completions.create(**kwargs).choices[0].message.content
    chunks = list(
        client.chat.completions.create(
            **kwargs, stream=True, stream_options={"include_usage": True}
        )
    )
    deltas = [c.choices[0].delta.content or "" for c in chunks if c.choices]
    assert "".join(deltas) == expected
    assert chunks[-1].usage.completion_tokens >= 1
