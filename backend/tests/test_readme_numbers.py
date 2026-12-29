import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
README = (ROOT / "README.md").read_text()
TESTING = (ROOT / "docs" / "TESTING.md").read_text()
SAME_ANSWERS = ROOT / "bench" / "results" / "same-answers-20261229-042844.json"
RECORDINGS = ROOT / "frontend" / "src" / "data" / "recordings"


@pytest.fixture
def numbers(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import readme_numbers

    yield readme_numbers
    sys.modules.pop("readme_numbers", None)


def test_the_tables_are_the_ones_from_the_result_files(numbers):
    new = "\n".join(numbers.table(numbers.read(numbers.IN_TURNS)))
    old = "\n".join(numbers.table(numbers.read(numbers.ONE_AFTER_THE_OTHER)))
    assert "| 8 | 156.6 (867 ms) | 40.8 (21.1 s) | 130.2 (1.4 s) |" in new
    assert new in README
    assert old in TESTING


def test_the_committed_chart_is_the_one_from_the_result_files(numbers):
    results = numbers.read(numbers.IN_TURNS)
    for name, color in numbers.COLORS.items():
        assert (numbers.IMAGES / name).read_text() == numbers.chart(results, color)


def test_the_text_for_people_who_do_not_see_the_chart_has_its_numbers(numbers):
    alt = re.search(r'src="docs/images/chart.svg"\s+alt="([^"]+)"', README)
    for result in numbers.read(numbers.IN_TURNS):
        speeds = ", ".join(f"{result[users]['total_tok_s']:.1f}" for users in (1, 2, 4))
        assert f"{speeds} and {result[8]['total_tok_s']:.1f}" in alt[1]


def test_the_sentences_under_the_table_have_the_numbers_of_the_files(numbers):
    on, off, other = numbers.read(numbers.IN_TURNS)
    mine, best_off = on[8]["total_tok_s"], max(level["total_tok_s"] for level in off.values())
    assert f"{mine / best_off:.1f} times the total speed" in README
    assert f"{mine:.1f} against {best_off:.1f}" in README

    def percent(a, b):
        return round((a / b - 1) * 100)

    leads = [percent(on[users]["total_tok_s"], other[users]["total_tok_s"]) for users in on]
    assert f"{min(leads[:3])} to {max(leads[:3])}% faster" in README
    assert f"With 8 users the table shows {leads[3]}%" in README
    gaps = on[8]["itl_p50"], other[8]["itl_p50"]
    assert f"{gaps[0]:.1f} ms on mine and {gaps[1]:.1f} ms there" in README
    assert f"which is {percent(gaps[1], gaps[0])}%" in README
    assert f"({gaps[0]:.1f} ms against {on[1]['itl_p50']:.1f} ms)" in README


@pytest.mark.parametrize("batching", ["on", "off"])
def test_the_text_of_the_moving_picture_has_the_numbers_of_the_recording(batching):
    alt = re.search(r'src="docs/images/side-by-side.gif" alt="([^"]+)"', README)[1]
    requests = json.loads((RECORDINGS / f"batching-{batching}.json").read_text())["requests"]
    served = max(request["done"] for request in requests) / 1000
    speed = sum(request["tokens"] for request in requests) / served
    assert f"{served:.1f} seconds, at {speed:.1f} tokens per second" in alt


def test_the_number_of_same_answers_is_the_one_from_the_file():
    result = json.loads(SAME_ANSWERS.read_text())
    assert f"{result['same']} of {result['questions']} answers are the same" in README
    assert f"The other {len(result['differences'])} part" in README
    apart = max(abs(a - b) * 100 for a, b in (d["p"] for d in result["differences"]))
    assert apart < 1 and f"at most {apart:.1f} percentage points apart" in TESTING


def test_times_are_in_ms_below_one_second(numbers):
    assert [numbers.duration(ms) for ms in (228.4, 999, 1000, 29982)] == [
        "228 ms",
        "999 ms",
        "1.0 s",
        "30.0 s",
    ]
