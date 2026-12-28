import asyncio
import time

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.api.deps import Scheduler, require_shared_secret
from app.api.sse import SSE_DONE, sse, sse_error
from app.api.validation import check_request
from app.errors import ApiError
from app.logging_setup import request_id_var
from app.schemas.chat import ChatRequest
from app.services.completions import CompletionFormat, build_gen_request
from app.services.scheduler import (
    ContextTooLongError,
    DoneEvent,
    ErrorEvent,
    PromptTooShortError,
    QueueFullError,
    SchedulerShutDownError,
    TokenEvent,
)

router = APIRouter(prefix="/v1", tags=["Inference"], dependencies=[Depends(require_shared_secret)])

DISCONNECT_CHECK_S = 0.25
REFUSALS = (QueueFullError, SchedulerShutDownError, ContextTooLongError, PromptTooShortError)


class EventReader:
    def __init__(self, out_queue: asyncio.Queue, request: Request, cancel_event) -> None:
        self._queue = out_queue
        self._request = request
        self._cancel = cancel_event
        self._last_check = time.monotonic()

    async def next_events(self) -> list[TokenEvent | DoneEvent | ErrorEvent] | None:
        """Every event that is ready (at least one), or None once the client has gone away."""
        while True:
            now = time.monotonic()
            if now - self._last_check >= DISCONNECT_CHECK_S:
                self._last_check = now
                if await self._request.is_disconnected():
                    self.cancel()
                    return None
            remaining = DISCONNECT_CHECK_S - (time.monotonic() - self._last_check)
            if self._queue.empty():
                try:
                    async with asyncio.timeout(max(remaining, 0.001)):
                        ready = [await self._queue.get()]
                except TimeoutError:
                    continue
            else:
                ready = [self._queue.get_nowait()]
            while True:
                try:
                    ready.append(self._queue.get_nowait())
                except asyncio.QueueEmpty:
                    return ready

    def cancel(self) -> None:
        """Frees the row at the next step. Does nothing to a request that has finished."""
        self._cancel.set()


def make_emit(loop: asyncio.AbstractEventLoop, out_queue: asyncio.Queue):
    def emit(event) -> None:
        try:
            loop.call_soon_threadsafe(out_queue.put_nowait, event)
        except RuntimeError:
            pass

    return emit


def api_error(problem: Exception | ErrorEvent) -> ApiError:
    """The HTTP error for a scheduler exception or for the error event of a failed request."""
    message = str(problem) if isinstance(problem, Exception) else problem.message
    if isinstance(problem, QueueFullError):
        return ApiError(429, message, code="queue_full", headers={"Retry-After": "2"})
    if isinstance(problem, SchedulerShutDownError):
        return ApiError(503, message, code="shutting_down")
    if isinstance(problem, ContextTooLongError):
        return ApiError(400, message, param="messages", code="context_length_exceeded")
    if isinstance(problem, PromptTooShortError):
        return ApiError(400, message, param="messages")
    if isinstance(problem, ErrorEvent):
        status = 503 if problem.code == "shutting_down" else 500
        return ApiError(status, message, code=problem.code)
    raise problem


def sse_frames(event, fmt: CompletionFormat, include_usage: bool) -> list[str]:
    if isinstance(event, ErrorEvent):
        return [sse_error(event.message, event.code), SSE_DONE]
    if isinstance(event, DoneEvent):
        usage = [sse(fmt.usage_chunk(event))] if include_usage else []
        return [sse(fmt.finish_chunk(event)), *usage, SSE_DONE]
    chunk = fmt.token_chunk(event)
    return [] if chunk is None else [sse(chunk)]


async def stream_answer(events: EventReader, fmt: CompletionFormat, include_usage: bool):
    try:
        yield sse(fmt.role_chunk())
        while ready := await events.next_events():
            out = [frame for event in ready for frame in sse_frames(event, fmt, include_usage)]
            if out:
                yield "".join(out)
            if isinstance(ready[-1], ErrorEvent | DoneEvent):
                return
    finally:
        # A client that closes the connection stops this generator here.
        events.cancel()


async def collect_answer(events: EventReader, fmt: CompletionFormat) -> dict:
    pieces: list[str] = []
    try:
        while ready := await events.next_events():
            for event in ready:
                if isinstance(event, ErrorEvent):
                    raise api_error(event)
                if isinstance(event, DoneEvent):
                    return fmt.completion("".join(pieces), event)
                pieces.append(event.text)
        raise ApiError(499, "client disconnected")
    finally:
        events.cancel()


@router.post("/chat/completions")
async def chat_completions(req: ChatRequest, request: Request, scheduler: Scheduler):
    settings = request.app.state.settings
    check_request(req, settings)

    out_queue: asyncio.Queue = asyncio.Queue()
    emit = make_emit(asyncio.get_running_loop(), out_queue)
    try:
        scheduler.check_admission()
        gen_request = await asyncio.to_thread(
            build_gen_request, scheduler.engine, req, request_id_var.get(), emit
        )
        scheduler.submit(gen_request)
    except REFUSALS as exc:
        raise api_error(exc) from exc

    events = EventReader(out_queue, request, gen_request.cancel)
    fmt = CompletionFormat(settings.model_id, scheduler.engine.tokenizer, req.debug)
    if not req.stream:
        return await collect_answer(events, fmt)
    return StreamingResponse(
        stream_answer(events, fmt, req.include_usage),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
