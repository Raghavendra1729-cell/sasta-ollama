import asyncio
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


@pytest.fixture
def script(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import join_pause_check

    monkeypatch.setattr(join_pause_check, "JOIN_AFTER_S", 0.01)
    yield join_pause_check
    for name in ("join_pause_check", "loadtest"):
        sys.modules.pop(name, None)


def answers(writer, joiner):
    async def ask(prompt, max_tokens):
        await asyncio.sleep(0.02)
        return writer if max_tokens > 100 else joiner

    return ask


def record(chunk_ms, error=None):
    ttft = chunk_ms[0] if chunk_ms else None
    return {"status": 200, "error": error, "chunk_ms": chunk_ms, "ttft_ms": ttft}


def test_reports_the_longest_gap_of_the_running_stream(script):
    ask = answers(record([5, 10, 15, 95, 100]), record([80, 90]))
    result = asyncio.run(script.measure_join(ask, "question"))
    assert result == {"longest_pause_ms": 80, "usual_gap_ms": 5, "joiner_ttft_ms": 80}


def test_stops_when_a_request_failed_or_the_streams_never_overlapped(script):
    with pytest.raises(SystemExit, match="a request failed: ReadError"):
        asyncio.run(script.measure_join(answers(record([1, 2], "ReadError"), record([1])), "q"))
    with pytest.raises(SystemExit, match="ended before"):
        asyncio.run(script.measure_join(answers(record([1, 2]), record([50])), "q"))
