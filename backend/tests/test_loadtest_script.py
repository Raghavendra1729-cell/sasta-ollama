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
