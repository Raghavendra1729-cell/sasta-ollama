import threading

from app.services.scheduler import DoneEvent, ErrorEvent, TokenEvent


class Sink:
    def __init__(self, timeout_s: float = 10.0, must_succeed: bool = False) -> None:
        self.events: list = []
        self.finished = threading.Event()
        self.timeout_s = timeout_s
        self.must_succeed = must_succeed

    def __call__(self, event) -> None:
        self.events.append(event)
        if isinstance(event, DoneEvent | ErrorEvent):
            self.finished.set()

    def wait(self) -> None:
        assert self.finished.wait(self.timeout_s), "request did not finish in time"
        if self.must_succeed:
            assert isinstance(self.events[-1], DoneEvent), self.events[-1]

    @property
    def tokens(self) -> list[int]:
        return [
            e.token_id for e in self.events if isinstance(e, TokenEvent) and e.token_id is not None
        ]

    @property
    def text(self) -> str:
        return "".join(e.text for e in self.events if isinstance(e, TokenEvent))

    @property
    def done(self) -> DoneEvent:
        return self.events[-1]
