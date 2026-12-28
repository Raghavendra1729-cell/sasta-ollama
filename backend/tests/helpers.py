import contextlib
import socket
import threading
import time

import uvicorn

from app.services.engine import Engine
from app.services.prefix_cache import PrefixKVCache
from app.services.sampler import SamplingParams
from app.services.scheduler import (
    BatchScheduler,
    DoneEvent,
    ErrorEvent,
    GenRequest,
    TokenEvent,
)
from tests.fakes import FakeModel, FakeTokenizer, make_fake_cache

WAIT_S = 10.0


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


def make_engine(model=None, chunk=512, eos=None, busy_chunk=None) -> Engine:
    model = model or FakeModel()
    prefix_cache = PrefixKVCache(max_entries=4, max_memory_mb=16, ttl_seconds=60)
    return Engine(
        model,
        FakeTokenizer(model.vocab, eos),
        prefix_cache,
        chunk,
        busy_chunk,
        cache_factory=make_fake_cache,
    )


def make_scheduler(engine=None, max_batch=4, max_queue=8, max_context=4096) -> BatchScheduler:
    return BatchScheduler(
        engine or make_engine(),
        max_batch=max_batch,
        max_queue=max_queue,
        max_context=max_context,
    )


def manual_scheduler(**kwargs):
    """A scheduler whose loop thread is stopped, so a test can call _turn() itself."""
    scheduler = make_scheduler(**kwargs)
    scheduler.shutdown()
    scheduler._stopping = False
    return scheduler


def run_turns(scheduler, sinks, limit=200):
    for _ in range(limit):
        if all(sink.finished.is_set() for sink in sinks):
            return
        scheduler._turn()
    raise AssertionError("requests did not finish")


def prompt(text: str) -> list[int]:
    return FakeTokenizer().encode(text)


def request(text="hello", max_tokens=20, temperature=0.0, stop=None, **kwargs):
    sink = Sink()
    params = SamplingParams(temperature=temperature, max_tokens=max_tokens, stop=stop or [])
    ids = kwargs.pop("ids", None) or prompt(text)
    prefix_len = kwargs.pop("prefix_len", 0)
    if prefix_len:
        kwargs["prefix_key"] = tuple(ids[:prefix_len])
    return GenRequest(id=text, prompt_ids=ids, params=params, emit=sink, **kwargs), sink


def wait_until(condition, what="condition", timeout_s=WAIT_S) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.002)
    raise AssertionError(f"timed out waiting for {what}")


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextlib.contextmanager
def running_server(app, load_timeout_s=WAIT_S):
    """Serves the app on a free port and gives its address once the model is loaded."""
    port = free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_config=None, access_log=False)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    def loaded():
        assert not app.state.host.error, app.state.host.error
        return server.started and app.state.host.scheduler

    try:
        wait_until(loaded, "the server to start", load_timeout_s)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=WAIT_S)
