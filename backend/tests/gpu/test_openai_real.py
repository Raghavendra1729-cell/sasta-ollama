import openai
import pytest

from app.config import settings
from app.main import create_app
from tests.helpers import running_server

pytestmark = pytest.mark.gpu

MESSAGES = [{"role": "user", "content": "Name one planet."}]


@pytest.fixture(scope="module")
def client():
    with running_server(create_app(), load_timeout_s=300) as url:
        yield openai.OpenAI(base_url=f"{url}/v1", api_key="unused", timeout=120)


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
