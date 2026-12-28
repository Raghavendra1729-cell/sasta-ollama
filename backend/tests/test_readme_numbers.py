import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def numbers(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import readme_numbers

    yield readme_numbers
    sys.modules.pop("readme_numbers", None)


def test_the_table_in_the_readme_is_the_one_from_the_result_files(numbers):
    table = "\n".join(numbers.table(numbers.read(numbers.DECEMBER)))
    assert "| 8 | 157.6 (1.5 s) | 30.0 (30.0 s) | 90.7 (3.1 s) |" in table
    assert table in (ROOT / "README.md").read_text()


def test_the_committed_chart_is_the_one_from_the_result_files(numbers):
    results = numbers.read(numbers.DECEMBER)
    for name, color in numbers.COLORS.items():
        assert (numbers.IMAGES / name).read_text() == numbers.chart(results, color)


def test_the_text_for_people_who_do_not_see_the_chart_has_its_numbers(numbers):
    on, off, other = numbers.read(numbers.DECEMBER)
    alt = re.search(
        r'src="docs/images/chart.svg"\s+alt="([^"]+)"', (ROOT / "README.md").read_text()
    )
    for result in (on, off, other):
        speeds = ", ".join(f"{result[users]['total_tok_s']:.1f}" for users in (1, 2, 4))
        assert f"{speeds} and {result[8]['total_tok_s']:.1f}" in alt[1]


def test_times_are_in_ms_below_one_second(numbers):
    assert [numbers.duration(ms) for ms in (228.4, 999, 1000, 29982)] == [
        "228 ms",
        "999 ms",
        "1.0 s",
        "30.0 s",
    ]
