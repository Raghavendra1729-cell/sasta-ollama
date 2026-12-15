from app.services.stops import TextOutput
from tests.fakes import FakeDetokenizer, FakeTokenizer


class TailingDetokenizer(FakeDetokenizer):
    def finalize(self) -> None:
        self.last_segment = "!"


def output(stops, detokenizer_class=FakeDetokenizer) -> TextOutput:
    return TextOutput(detokenizer_class(FakeTokenizer()), stops)


def test_text_passes_through_without_stops():
    out = output([])
    assert out.add(0) == ("a", False)
    assert out.add(1) == ("b", False)
    assert out.flush() == ("", False)


def test_text_that_could_start_a_stop_is_held_back_then_released():
    out = output(["bc"])
    assert out.add(0) == ("a", False)
    assert out.add(1) == ("", False)
    assert out.add(3) == ("bd", False)
    assert out.flush() == ("", False)


def test_a_stop_cuts_the_text_before_it():
    out = output(["bc"])
    out.add(0)
    out.add(1)
    assert out.add(2) == ("", True)


def test_stop_completed_by_the_final_flush():
    out = output(["b!"], TailingDetokenizer)
    out.add(0)
    assert out.add(1) == ("", False)
    assert out.flush() == ("", True)


def test_flush_sends_what_was_held():
    out = output(["bc"])
    out.add(1)
    assert out.flush() == ("b", False)
