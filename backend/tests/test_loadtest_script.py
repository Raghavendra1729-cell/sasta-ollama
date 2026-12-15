import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "loadtest.py"


@pytest.fixture(scope="module")
def loadtest():
    spec = importlib.util.spec_from_file_location("loadtest", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "given",
    [
        "http://127.0.0.1:8080",
        "http://127.0.0.1:8080/",
        "http://127.0.0.1:8080/v1",
        "http://127.0.0.1:8080/v1/",
    ],
)
def test_url_with_or_without_v1_gives_the_v1_form(loadtest, given):
    assert loadtest.normalize_url(given) == "http://127.0.0.1:8080/v1"


def test_model_list_failure_says_what_to_check(loadtest):
    import asyncio

    import httpx

    def not_json(request):
        return httpx.Response(404, text="Not Found")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(not_json)) as client:
            await loadtest.first_model_id(client, "http://h:1/v1")

    with pytest.raises(SystemExit, match="check --url"):
        asyncio.run(run())


def test_built_in_self_test_passes(loadtest):
    loadtest.self_test()


def test_only_shared_system_puts_a_system_prompt_in_front(loadtest):
    assert loadtest.scenario_messages("shared-system", "q")[0]["role"] == "system"
    for scenario in ("distinct", "long-burst"):
        assert loadtest.scenario_messages(scenario, "q") == [{"role": "user", "content": "q"}]


def test_shared_secret_from_the_environment_is_sent(loadtest, monkeypatch):
    monkeypatch.setenv("SHARED_SECRET", "s3cret")
    assert loadtest.auth_headers() == {"X-Shared-Secret": "s3cret"}
    monkeypatch.setenv("SHARED_SECRET", "")
    assert loadtest.auth_headers() == {}


def test_model_list_401_asks_for_the_secret(loadtest):
    import asyncio

    import httpx

    def refused(request):
        return httpx.Response(401, json={"error": {"message": "Missing or wrong secret."}})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(refused)) as client:
            await loadtest.first_model_id(client, "http://h:1/v1")

    with pytest.raises(SystemExit, match="SHARED_SECRET"):
        asyncio.run(run())


@pytest.fixture(scope="module")
def prefix_check():
    import sys

    sys.path.insert(0, str(SCRIPT.parent))
    try:
        spec = importlib.util.spec_from_file_location(
            "prefix_cache_check", SCRIPT.parent / "prefix_cache_check.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(SCRIPT.parent))
    return module


def test_prefix_check_stops_on_an_error_frame(prefix_check):
    import httpx

    def broken_stream(request):
        body = 'data: {"error": {"message": "inference failed", "code": "inference_failed"}}\n\n'
        return httpx.Response(200, text=body + "data: [DONE]\n\n")

    with httpx.Client(transport=httpx.MockTransport(broken_stream)) as client:
        with pytest.raises(SystemExit, match="inference failed"):
            prefix_check.stream_once(client, "http://h:1/v1", "m")
