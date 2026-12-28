import asyncio
import socket
import sys
import time
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
OK = {"status": 200, "error": None}
NOT_READY = {"status": 503, "error": "http 503"}
SLEEPER = (sys.executable, "-c", "import time; time.sleep(60)")


@pytest.fixture
def servers(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import servers

    yield servers
    for name in ("servers", "loadtest"):
        sys.modules.pop(name, None)


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def answering(*records):
    left = list(records)

    async def ask(prompt, max_tokens):
        return left.pop(0) if len(left) > 1 else left[0]

    return ask


def test_waits_for_the_first_answer_and_stops_the_server_at_the_end(servers, monkeypatch):
    monkeypatch.setattr(servers, "RETRY_S", 0.01)
    server = servers.Server("sleeper", free_port(), SLEEPER)

    async def run():
        async with servers.running(server, answering(NOT_READY, NOT_READY, OK)) as process:
            assert process.poll() is None
        return process

    assert asyncio.run(run()).poll() is not None


def test_stops_the_server_when_the_measurement_fails(servers):
    seen = []

    async def run():
        async with servers.running(servers.Server("s", free_port(), SLEEPER), answering(OK)) as p:
            seen.append(p)
            raise RuntimeError("measurement failed")

    with pytest.raises(RuntimeError, match="measurement failed"):
        asyncio.run(run())
    assert seen[0].poll() is not None


def test_a_server_that_dies_while_starting_shows_its_last_words(servers):
    dying = (sys.executable, "-c", "raise SystemExit('no such model')")

    async def run():
        async with servers.running(servers.Server("s", free_port(), dying), answering(NOT_READY)):
            pass

    with pytest.raises(SystemExit, match="no such model"):
        asyncio.run(run())


def test_never_measures_a_server_that_somebody_else_started(servers):
    async def run(port):
        async with servers.running(servers.Server("s", port, SLEEPER), answering(OK)):
            pass

    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        with pytest.raises(SystemExit, match=f"port {port}"):
            asyncio.run(run(port))


def test_the_server_runs_with_its_defaults_and_only_for_this_mac(servers, monkeypatch):
    env = servers.sasta("off").env
    assert env["BATCHING"] == "off" and env["MODEL_ID"] == servers.MODEL
    assert env["HOST"] == "127.0.0.1" and env["SASTA_SKIP_DOTENV"] == "1"
    assert "127.0.0.1" in servers.mlx_lm().command

    monkeypatch.setenv("HOST", "0.0.0.0")
    monkeypatch.setenv("MAX_QUEUE", "1")
    show = "import os; raise SystemExit([os.environ.get(n) for n in ('HOST', 'MAX_QUEUE', 'X')])"
    server = servers.Server("s", free_port(), (sys.executable, "-c", show), {"X": "set"})

    async def run():
        async with servers.running(server, answering(NOT_READY)):
            pass

    with pytest.raises(SystemExit, match=r"\[None, None, 'set'\]"):
        asyncio.run(run())


def cooling(servers, monkeypatch, speeds):
    """Runs cool_down with a clock that only moves when it rests, on a Mac with these speeds."""
    rests = []

    async def rest(seconds):
        rests.append(seconds)

    async def speed(ask):
        return speeds.pop(0) if len(speeds) > 1 else speeds[0]

    monkeypatch.setattr(servers.asyncio, "sleep", rest)
    monkeypatch.setattr(servers, "single_user_speed", speed)
    return rests, asyncio.run(servers.cool_down(None, 40.0, 20))


def test_a_mac_at_its_normal_speed_only_rests(servers, monkeypatch):
    rests, note = cooling(servers, monkeypatch, [39.0])
    assert rests == [20]
    assert note == {"rested_s": 20, "check_tok_s": 39.0, "normal_tok_s": 40.0}


def test_a_hot_mac_rests_until_one_request_is_fast_again(servers, monkeypatch):
    rests, note = cooling(servers, monkeypatch, [30.0, 35.0, 38.5])
    assert rests == [20, servers.RECHECK_S, servers.RECHECK_S]
    assert note["rested_s"] == 20 + 2 * servers.RECHECK_S and note["check_tok_s"] == 38.5


def test_waiting_for_a_cool_mac_has_a_limit_and_the_note_shows_it(servers, monkeypatch):
    _, note = cooling(servers, monkeypatch, [30.0])
    assert note["rested_s"] <= servers.LONGEST_REST_S and note["check_tok_s"] == 30.0


def test_single_user_speed_stops_on_a_failed_request(servers):
    with pytest.raises(SystemExit, match="http 503"):
        asyncio.run(servers.single_user_speed(answering(NOT_READY)))
    record = {**OK, "decode_tok_s": 43.2}
    assert asyncio.run(servers.single_user_speed(answering(record))) == 43.2


def test_start_limit_ends_a_server_that_never_answers(servers, monkeypatch):
    monkeypatch.setattr(servers, "RETRY_S", 0.01)
    monkeypatch.setattr(servers, "START_LIMIT_S", 0.1)
    started = time.monotonic()

    async def run():
        async with servers.running(servers.Server("s", free_port(), SLEEPER), answering(NOT_READY)):
            pass

    with pytest.raises(SystemExit, match="did not start"):
        asyncio.run(run())
    assert time.monotonic() - started < 10
