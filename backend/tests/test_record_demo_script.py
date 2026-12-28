import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
QUESTIONS = [f"question {i}" for i in range(6)]


@pytest.fixture
def script(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import record_demo

    monkeypatch.setattr(record_demo, "INTERVAL_S", 0.01)
    yield record_demo
    for name in ("record_demo", "quiet_mac", "servers", "loadtest"):
        sys.modules.pop(name, None)


def server_stats(rows, waiting=0):
    return {
        "active": len(rows),
        "waiting": waiting,
        "max_batch": 8,
        "max_queue": 8,
        "batching": "on",
        "memory_gb": 2.1,
        "rows": [
            {"id": f"req_{i}", "generated": 3, "max_tokens": 128, "admitted_at": 1.5, **row}
            for i, row in enumerate(rows)
        ],
        "totals": {"requests": 4, "rejected_429": 0},
    }


def frame(rows, waiting=0):
    return {"t": 0, "stats": server_stats([{}] * rows, waiting)}


def test_a_frame_keeps_only_what_the_lanes_need(script):
    assert script.lane_stats(server_stats([{}, {"state": "prefill"}], waiting=2)) == {
        "waiting": 2,
        "max_batch": 8,
        "max_queue": 8,
        "batching": "on",
        "rows": [
            {"id": "req_0", "generated": 3},
            {"id": "req_1", "generated": 3, "state": "prefill"},
        ],
        "totals": {"rejected_429": 0},
    }


def test_every_user_asks_one_question_after_the_other(script):
    running, most, asked = 0, 0, []

    async def ask(question, max_tokens):
        nonlocal running, most
        running, most = running + 1, max(most, running + 1)
        asked.append(question)
        await asyncio.sleep(0.03)
        running -= 1
        return {"status": 200, "error": None, "ttft_ms": 10.0, "completion_tokens": 7}

    async def fetch():
        return server_stats([{}] * running)

    requests, frames = asyncio.run(script.record_run(ask, fetch, [QUESTIONS[:3], QUESTIONS[3:]], 8))
    assert most == 2 and asked[:2] == ["question 0", "question 3"]
    assert [r["user"] for r in sorted(requests, key=lambda r: r["sent"])][:2] == [0, 1]
    assert len(requests) == 6 and all(r["tokens"] == 7 for r in requests)
    assert all(r["sent"] <= r["first_token"] <= r["done"] for r in requests)
    times = [f["t"] for f in frames]
    assert times == sorted(times) and times[0] == 0
    assert times[-1] >= max(r["done"] for r in requests)
    assert max(len(f["stats"]["rows"]) for f in frames) == 2 and frames[-1]["stats"]["rows"] == []


def test_a_failed_request_ends_the_recording(script):
    async def ask(question, max_tokens):
        return {"status": 429, "error": None}

    async def fetch():
        return server_stats([])

    with pytest.raises(SystemExit, match="429"):
        asyncio.run(script.record_run(ask, fetch, [QUESTIONS[:1]], 8))


def test_a_run_has_to_show_a_full_batch_or_a_queue(script):
    script.check_run("on", [frame(3), frame(8)], users=8)
    script.check_run("off", [frame(1, waiting=7)], users=8)
    with pytest.raises(SystemExit, match="never ran 8 requests"):
        script.check_run("on", [frame(3)], users=8)
    with pytest.raises(SystemExit, match="queue"):
        script.check_run("off", [frame(1, waiting=2)], users=8)
    failed = {"t": 0, "stats": None}
    with pytest.raises(SystemExit, match="polls failed"):
        script.check_run("on", [frame(8), failed, failed], users=8)


def answer_stream(finish="stop"):
    def event(payload):
        return f"data: {json.dumps(payload)}\n\n"

    def step(text, token, p):
        info = {"step": 0, "itl_ms": 21.5, "batch_size": 1, "top5": [{"token": token, "p": p}]}
        return event({"choices": [{"delta": {"content": text}}], "sasta": info})

    stats = {"ttft_ms": 210.0, "decode_tps": 44.0}
    last = {"choices": [{"delta": {}, "finish_reason": finish}], "sasta": {"stats": stats}}
    body = step("Soft", "Soft", 0.8) + step(" rain", " wind", 0.6)
    return body + event(last) + "data: [DONE]\n\n"


def record_answer(script, stream):
    bodies = []

    def handle(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, text=stream)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            return await script.record_answer(client, "http://h:1/v1")

    return asyncio.run(run()), bodies[0]


def test_the_answer_keeps_the_five_candidates_of_every_step(script):
    answer, body = record_answer(script, answer_stream())
    assert body["debug"] is True and body["temperature"] == 0.7
    assert answer["steps"][1] == {
        "text": " rain",
        "itl_ms": 21.5,
        "batch_size": 1,
        "top5": [{"token": " wind", "p": 0.6}],
    }
    assert answer["finish"] == "stop" and answer["stats"]["decode_tps"] == 44.0


def test_an_answer_that_was_cut_off_is_not_kept(script):
    with pytest.raises(SystemExit, match="cut off"):
        record_answer(script, answer_stream("length"))


def test_the_machine_is_named_without_its_serial_number(script, monkeypatch):
    hardware = {"machine_name": "MacBook Air", "serial_number": "SECRET", "chip_type": "Apple M2"}

    def run_command(*cmd):
        if cmd[0] == "system_profiler":
            return json.dumps({"SPHardwareDataType": [hardware]})
        return str(16 * 2**30)

    monkeypatch.setattr(script, "run_command", run_command)
    monkeypatch.setattr(script, "machine_info", lambda: {"cpu": "Apple M2", "load_average": [1]})
    machine = script.this_machine()
    assert machine == {
        "name": "MacBook Air",
        "memory_gb": 16,
        "cpu": "Apple M2",
        "load_average": [1],
    }
