import contextlib
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


@pytest.fixture
def script(monkeypatch, tmp_path):
    """The script with servers that answer at once, on a Mac that is always cool."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    monkeypatch.chdir(SCRIPTS.parent)
    import compare_servers

    asked = []

    @contextlib.asynccontextmanager
    async def running(server, ask):
        yield

    async def run_level(client, args, model, tokenizer, messages_by_user):
        questions = [m[0]["content"] for own in messages_by_user for _, m in own]
        asked.append((args.url, questions))
        speed = 10.0 * len(messages_by_user) + len(asked) / 100
        return {"summary": {"total_tok_s": speed, "ttft_p50": 250.0}, "requests": []}

    async def cool():
        pass

    for name, value in {
        "running": running,
        "run_level": run_level,
        "wait_until_cool": cool,
        "heat_level": lambda: 1,
        "require_quiet_mac": lambda: None,
        "load_tokenizer": lambda name: None,
        "OUT": tmp_path,
    }.items():
        monkeypatch.setattr(compare_servers, name, value)
    compare_servers.asked = asked
    yield compare_servers
    for name in ("compare_servers", "readme_numbers", "quiet_mac", "servers", "loadtest"):
        sys.modules.pop(name, None)


def saved(folder):
    results = [json.loads(path.read_text()) for path in folder.glob("*.json")]
    return {result["label"]: result for result in results}


def test_every_server_runs_first_second_and_last_once(script):
    labels = [[server.label for server in script.order(n)] for n in range(3)]
    assert [sorted(turns) for turns in zip(*labels, strict=True)] == [sorted(labels[0])] * 3


def test_all_servers_get_the_same_questions_and_no_question_twice(script):
    script.main()
    by_server = {}
    for url, questions in script.asked:
        by_server.setdefault(url, []).extend(questions)
    mine, other = by_server.values()  # batching on and off share one port
    assert len(set(other)) == len(other) == 3 * 3 * (1 + 2 + 4 + 8)
    assert sorted(mine) == sorted(other * 2)


def test_the_files_have_the_format_of_the_load_test(script, tmp_path, capsys):
    script.main()
    results = saved(tmp_path)
    assert sorted(results) == [
        "mlx-lm-server-distinct",
        "sasta-batching-off-distinct",
        "sasta-batching-on-distinct",
    ]
    result = results["sasta-batching-on-distinct"]
    assert result["settings"]["runs"] == 3 and result["settings"]["max_tokens"] == 128
    assert [level["users"] for level in result["levels"]] == [1, 2, 4, 8]
    speeds = [run["summary"]["total_tok_s"] for run in result["levels"][3]["runs"]]
    assert result["levels"][3]["summary"]["total_tok_s"] == sorted(speeds)[1]
    assert result["levels"][3]["runs"][0]["heat_level_after"] == 1
    assert "| Users | My server, batching on |" in capsys.readouterr().out


def test_no_round_starts_that_would_not_fit_into_the_time(script, tmp_path, monkeypatch):
    clock = iter(range(0, 100_000, 1000))
    monkeypatch.setattr(script.time, "monotonic", lambda: next(clock))
    script.main()
    assert saved(tmp_path)["mlx-lm-server-distinct"]["settings"]["runs"] == 1


def test_finished_rounds_are_kept_when_a_later_one_fails(script, tmp_path, monkeypatch):
    run_level = script.run_level

    async def fails_in_the_second_round(*args):
        if len(script.asked) == 15:
            raise RuntimeError("the server is gone")
        return await run_level(*args)

    monkeypatch.setattr(script, "run_level", fails_in_the_second_round)
    with pytest.raises(RuntimeError, match="the server is gone"):
        script.main()
    assert saved(tmp_path)["sasta-batching-off-distinct"]["settings"]["runs"] == 1
