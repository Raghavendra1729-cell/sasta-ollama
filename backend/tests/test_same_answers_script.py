import asyncio
import contextlib
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def step(text, *top5):
    """One token of an answer, with the candidates as (token, probability)."""
    top5 = top5 or ((text, 0.9), ("other", 0.05))
    return {"text": text, "batch_size": 8, "top5": [{"token": t, "p": p} for t, p in top5]}


@pytest.fixture
def script(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import same_answers

    yield same_answers
    for name in ("same_answers", "record_demo", "quiet_mac", "servers", "loadtest"):
        sys.modules.pop(name, None)


def test_equal_answers_have_no_difference(script):
    answer = [step("A"), step(" hash"), step(" map")]
    assert script.first_difference(answer, answer) is None


def test_the_first_difference_says_where_and_how_likely_both_tokens_were(script):
    alone = [step("A"), step(" big", (" big", 0.41), (" large", 0.4)), step(" map")]
    batched = [step("A"), step(" large", (" large", 0.41), (" big", 0.4)), step(" key")]
    found = script.first_difference(alone, batched)
    assert found == {
        "token": 2,
        "alone": " big",
        "batched": " large",
        "p": [0.41, 0.4],
    }


def test_an_answer_that_ends_earlier_parts_at_the_end_token(script):
    longer = [step("Yes"), step(",", (",", 0.5), (script.END, 0.49))]
    found = script.first_difference([step("Yes")], longer)
    assert (found["token"], found["alone"], found["batched"]) == (2, script.END, ",")
    assert found["p"] == [0.49, 0.5]


def test_the_same_questions_one_at_a_time_and_eight_at_a_time(script, monkeypatch, tmp_path):
    """Servers that answer at once. With batching on, the answer to question 3 is another one."""
    seen = {"off": [], "on": []}
    most = {"off": 0, "on": 0}
    now = {"batching": None, "running": 0}

    @contextlib.asynccontextmanager
    async def running(server, ask):
        now["batching"] = server.env["BATCHING"]
        yield

    async def read_answer(client, url, question, sampling):
        batching = now["batching"]
        seen[batching].append(question)
        now["running"] += 1
        most[batching] = max(most[batching], now["running"])
        await asyncio.sleep(0)
        now["running"] -= 1
        other = batching == "on" and question == "question 3"
        return [step("A"), step(" large" if other else " big")], {}, "stop"

    questions = [f"question {n}" for n in range(60)]
    monkeypatch.setattr(script, "running", running)
    monkeypatch.setattr(script, "read_answer", read_answer)
    monkeypatch.setattr(script, "load_questions", lambda path: questions)
    monkeypatch.setattr(script, "load_tokenizer", lambda name: None)
    monkeypatch.setattr(script, "OUT", tmp_path)
    script.main()

    assert most == {"off": 1, "on": 8}
    assert seen["off"] == questions[:48] and sorted(seen["on"]) == sorted(seen["off"])
    result = json.loads(next(tmp_path.glob("same-answers-*.json")).read_text())
    assert (result["questions"], result["same"], result["tokens"]) == (48, 47, 96)
    assert [d["question"] for d in result["differences"]] == ["question 3"]
