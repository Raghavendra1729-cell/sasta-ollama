import argparse
import asyncio
import importlib.util
import json
from pathlib import Path

import httpx
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "loadtest.py"
QUESTIONS = [f"question number {i} about topic {i * 7}?" for i in range(30)]


class WordTokenizer:
    def encode(self, text, add_special_tokens=True):
        return text.split()


@pytest.fixture(scope="module")
def loadtest():
    spec = importlib.util.spec_from_file_location("loadtest", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def with_server(answer, use):
    """Runs `use(client)` against a server whose every answer is `answer(request)`."""

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            return await use(client)

    return asyncio.run(run())


def delta(text):
    return "data: " + json.dumps({"choices": [{"delta": {"content": text}}]})


def request_record(loadtest, lines, status=200):
    """What the load test notes about a request that is answered with these lines."""
    return with_server(
        lambda request: httpx.Response(status, text="\n".join(lines)),
        lambda client: loadtest.send_request(
            client, "http://h:1/v1", "m", [], 8, 0, WordTokenizer()
        ),
    )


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
    with pytest.raises(SystemExit, match="check --url"):
        with_server(
            lambda request: httpx.Response(404, text="Not Found"),
            lambda client: loadtest.first_model_id(client, "http://h:1/v1"),
        )


def test_percentiles_are_measured_values_by_nearest_rank(loadtest):
    values = [15, 20, 35, 40, 50]
    assert [loadtest.percentile(values, p) for p in (50, 95, 99)] == [35, 50, 50]
    assert loadtest.percentile(list(range(1, 101)), 95) == 95
    assert loadtest.percentile([7], 99) == 7
    assert loadtest.percentile([], 50) is None


def test_high_percentiles_are_left_out_of_small_samples(loadtest):
    if_enough = loadtest.percentile_if_enough
    assert if_enough(list(range(19)), 95) is None and if_enough(list(range(20)), 95) == 18
    assert if_enough(list(range(99)), 99) is None and if_enough(list(range(100)), 99) == 98
    assert if_enough([4], 50) == 4 and if_enough([], 50) is None


def test_only_data_lines_of_a_stream_are_read(loadtest):
    for line in ("", ": keep-alive", "data: [DONE]", "data: not json"):
        assert loadtest.parse_stream_line(line) is None
    assert loadtest.parse_stream_line('data: {"a": 1}') == {"a": 1}


def test_every_request_gets_its_own_question(loadtest):
    allocator = loadtest.Allocator(QUESTIONS, "distinct", None, 0)
    taken = allocator.take(2) + allocator.take(1)
    assert [number for number, _ in taken] == [0, 1, 2]
    assert [messages for _, messages in taken] == [
        [{"role": "user", "content": question}] for question in QUESTIONS[:3]
    ]


def test_long_prompts_are_long_enough_different_and_repeatable(loadtest):
    lengths = loadtest.question_lengths(WordTokenizer(), QUESTIONS)
    build = loadtest.build_long_prompt
    first = build(QUESTIONS, lengths, 0, 100)
    assert first == build(QUESTIONS, lengths, 0, 100) != build(QUESTIONS, lengths, 1, 100)
    assert len(first.split()) >= 100
    with pytest.raises(ValueError, match="below 10000"):
        build(QUESTIONS, lengths, 0, 10000)


@pytest.mark.parametrize(
    ("questions", "over", "message"),
    [
        (QUESTIONS[:7], {}, "need 63 questions"),
        ([], {}, "no questions"),
        (["same", "same"], {}, "duplicate lines"),
        (QUESTIONS, {"scenario": "long-burst", "long_tokens": 99999}, "below --long-tokens"),
    ],
)
def test_settings_that_do_not_fit_the_questions_stop_the_load_test(
    loadtest, questions, over, message
):
    base = {"scenario": "distinct", "questions": "q.txt", "long_tokens": 100}
    args = argparse.Namespace(**{**base, "requests_per_user": 3, "runs": 3, **over})
    lengths = loadtest.question_lengths(WordTokenizer(), questions)
    with pytest.raises(SystemExit, match=message):
        loadtest.check_questions(args, questions, [3, 4], lengths)


def test_speed_and_gaps_come_from_the_times_of_the_chunks(loadtest):
    timing = loadtest.derive_timing([0.5, 0.6, 0.8, 1.5], 4)
    assert timing["chunk_ms"] == [500, 600, 800, 1500]
    assert timing["decode_tok_s"] == pytest.approx(3.0)
    assert timing["itl_p50_ms"] == pytest.approx(200) and timing["itl_max_ms"] == pytest.approx(700)
    assert loadtest.derive_timing([0.5], 1)["decode_tok_s"] is None
    assert loadtest.derive_timing([], 0)["itl_max_ms"] is None


def test_the_label_says_which_server_and_which_scenario(loadtest):
    label = loadtest.derive_label
    assert label({"batching": "on"}, "distinct") == "sasta-batching-on-distinct"
    assert label({"memory_gb": 1}, "distinct") == "openai-server-distinct"
    assert label(None, "shared-system") == "openai-server-shared-system"


def test_a_request_is_measured_or_says_what_went_wrong(loadtest):
    good = request_record(
        loadtest, [delta("a b "), "data: null", delta("c "), delta("d e f"), "data: [DONE]"]
    )
    assert good["error"] is None and good["completion_tokens"] == 6
    assert len(good["chunk_ms"]) == 3
    broken = request_record(loadtest, [delta("a"), 'data: {"error": {"message": "boom"}}'])
    assert broken["error"] == "boom"
    empty_delta = request_record(loadtest, ['data: {"choices": [{"delta": null}]}', delta("x")])
    assert empty_delta["error"] is None and empty_delta["completion_tokens"] == 1
    assert request_record(loadtest, [], 429)["rate_limited"]
    assert request_record(loadtest, ['data: {"choices": []}'])["error"] == "no content"


def test_failed_requests_are_counted_and_left_out_of_the_speed(loadtest):
    good = request_record(loadtest, [delta("a b "), delta("c "), delta("d e f")])
    broken = request_record(loadtest, [delta("a"), 'data: {"error": {"message": "boom"}}'])
    refused = request_record(loadtest, [], 429)
    summary = loadtest.summarize([good, broken, refused], [{"t": 0, "memory_gb": 2.5}], 2.0)
    assert (summary["ok"], summary["errors"], summary["rate_limited"]) == (1, 1, 1)
    assert summary["total_tok_s"] == 3.0 and summary["ttft_p95"] is None
    assert summary["max_sampled_active_memory_gb"] == 2.5


def test_every_user_sends_its_own_requests(loadtest):
    args = argparse.Namespace(url="http://h:1/v1", max_tokens=8, temperature=0)
    asked = []

    def answer(request):
        if request.method == "GET":
            return httpx.Response(404)
        asked.append(json.loads(request.content)["messages"][0]["content"])
        return httpx.Response(200, text=delta("one two"))

    allocator = loadtest.Allocator(QUESTIONS, "distinct", None, 0)
    messages = [allocator.take(2) for _ in range(3)]
    run = with_server(
        answer,
        lambda client: loadtest.run_level(client, args, "m", WordTokenizer(), messages),
    )
    assert sorted(asked) == sorted(QUESTIONS[:6])
    assert sorted(r["request_no"] for r in run["requests"]) == list(range(6))
    assert run["summary"]["ok"] == 6


def test_a_level_reports_its_median_run_and_the_spread(loadtest):
    runs = [{"summary": {"total_tok_s": speed}} for speed in (40.0, 90.0, 70.0)]
    level = loadtest.level_result(4, runs)
    assert level["summary"]["total_tok_s"] == 70.0 and level["spread"] == (40.0, 90.0)
    assert level["runs"] == runs


def test_the_table_of_saved_results_says_from_which_day_each_is(loadtest, capsys):
    results = SCRIPT.parents[1] / "bench" / "results"
    loadtest.compare(sorted(results.glob("sasta-batching-on-distinct-*.json")))
    header = capsys.readouterr().out.splitlines()[0]
    assert "sasta-batching-on-distinct 2026-12-15: total tok/s" in header
    assert "sasta-batching-on-distinct 2026-12-29: total tok/s" in header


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
    refused = httpx.Response(401, json={"error": {"message": "Missing or wrong secret."}})
    with pytest.raises(SystemExit, match="SHARED_SECRET"):
        with_server(
            lambda request: refused, lambda client: loadtest.first_model_id(client, "http://h:1/v1")
        )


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
    def broken_stream(request):
        body = 'data: {"error": {"message": "inference failed", "code": "inference_failed"}}\n\n'
        return httpx.Response(200, text=body + "data: [DONE]\n\n")

    with httpx.Client(transport=httpx.MockTransport(broken_stream)) as client:
        with pytest.raises(SystemExit, match="inference failed"):
            prefix_check.stream_once(client, "http://h:1/v1", "m")
