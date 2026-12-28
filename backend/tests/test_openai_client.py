import dataclasses

import openai
import pytest

from app.config import settings
from app.main import create_app
from tests.helpers import make_engine, running_server

MESSAGES = [{"role": "user", "content": "Say hello"}]


@pytest.fixture(scope="module")
def client():
    with running_server(create_app(lambda config: make_engine())) as url:
        yield openai.OpenAI(base_url=f"{url}/v1", api_key="unused")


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
    with running_server(create_app(lambda config: make_engine(), config)) as url:
        good = openai.OpenAI(base_url=f"{url}/v1", api_key="s3cret", max_retries=0)
        reply = good.chat.completions.create(
            model=settings.model_id, messages=MESSAGES, max_tokens=2
        )
        assert reply.choices[0].message.content
        wrong = openai.OpenAI(base_url=f"{url}/v1", api_key="wrong", max_retries=0)
        with pytest.raises(openai.AuthenticationError):
            wrong.models.list()
