import dataclasses

import openai
import pytest

from app.config import settings
from app.main import create_app
from tests.fakes import FakeModel
from tests.helpers import make_engine, running_server, wait_until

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


def test_a_streaming_client_that_leaves_frees_its_row():
    model = FakeModel()
    model.delay_s = 0.01
    app = create_app(lambda config: make_engine(model))
    with running_server(app) as url:
        client = openai.OpenAI(base_url=f"{url}/v1", api_key="unused")
        stream = client.chat.completions.create(
            model=settings.model_id, messages=MESSAGES, max_tokens=400, stream=True
        )
        next(stream)
        next(stream)
        stream.close()
        scheduler = app.state.host.scheduler
        wait_until(lambda: scheduler.stats()["active"] == 0, "the row to be free")
        totals = scheduler.stats()["totals"]
    assert totals["cancelled"] == 1
    assert totals["tokens_generated"] < 400
