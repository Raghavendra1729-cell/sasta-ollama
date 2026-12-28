import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx

from app.services.engine import Engine, Prefill
from app.services.metrics import RequestTiming, SchedulerMetrics
from app.services.sampler import SamplingParams, sample_batch
from app.services.stops import TextOutput

logger = logging.getLogger("sasta_ollama.scheduler")


INFERENCE_FAILED = "inference failed; see server log"
SHUTTING_DOWN = "server shutting down"
SHUTDOWN_JOIN_S = 30.0


class QueueFullError(Exception):
    pass


class ContextTooLongError(Exception):
    pass


class PromptTooShortError(ValueError):
    pass


class SchedulerShutDownError(RuntimeError):
    pass


@dataclass
class TokenEvent:
    text: str
    token_id: int | None
    step: int
    itl_ms: float
    batch_size: int
    top5: list[tuple[int, float]] | None


@dataclass
class DoneEvent:
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    stats: dict[str, Any]


@dataclass
class ErrorEvent:
    message: str
    code: str = "inference_failed"


@dataclass
class InFlight:
    rows: list["GenRequest"]
    tokens: mx.array
    top5: tuple[mx.array, mx.array] | None
    emitted: bool = False


@dataclass
class GenRequest:
    id: str
    prompt_ids: list[int]
    params: SamplingParams
    emit: Callable[[Any], None]
    debug: bool = False
    prefix_key: tuple[int, ...] | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    finished: bool = False

    prefill: Prefill | None = None
    next_token: int = 0

    output: TextOutput | None = None
    generated: int = 0
    timing: RequestTiming = field(default_factory=RequestTiming)


class BatchScheduler:
    def __init__(
        self,
        engine: Engine,
        max_batch: int,
        max_queue: int,
        max_context: int,
    ) -> None:
        self.engine = engine
        self.max_batch = max_batch
        self.max_queue = max_queue
        self.max_context = max_context

        self._cond = threading.Condition()
        self._waiting: deque[GenRequest] = deque()
        self._active: list[GenRequest] = []
        self._prefilling: list[GenRequest] = []
        self._batch = engine.new_batch()
        self._inflight: InFlight | None = None
        self._stopping = False

        self.metrics = SchedulerMetrics()

        self._thread = threading.Thread(target=self._run, name="mlx-gpu-loop", daemon=True)
        self._thread.start()

    def submit(self, request: GenRequest) -> None:
        if len(request.prompt_ids) < 2:
            raise PromptTooShortError("The prompt must have at least 2 tokens.")
        if len(request.prompt_ids) >= self.max_context:
            raise ContextTooLongError(
                f"Prompt has {len(request.prompt_ids)} tokens; the context limit is "
                f"{self.max_context}."
            )
        with self._cond:
            self._raise_if_not_admitting()
            request.params.stop = [stop for stop in request.params.stop if stop]
            request.params.max_tokens = min(
                request.params.max_tokens, self.max_context - len(request.prompt_ids)
            )
            self.metrics.record_request()
            self._waiting.append(request)
            waiting = len(self._waiting)
            self._cond.notify_all()
        logger.info(
            "request queued",
            extra={
                "fields": {
                    "request_id": request.id,
                    "prompt_tokens": len(request.prompt_ids),
                    "max_tokens": request.params.max_tokens,
                    "waiting": waiting,
                }
            },
        )

    def shutdown(self) -> None:
        with self._cond:
            self._stopping = True
            self._cond.notify_all()
        self._thread.join(timeout=SHUTDOWN_JOIN_S)

    def check_admission(self) -> None:
        with self._cond:
            self._raise_if_not_admitting()

    def _raise_if_not_admitting(self) -> None:
        if self._stopping:
            raise SchedulerShutDownError(SHUTTING_DOWN)
        if len(self._waiting) >= self.max_queue:
            self.metrics.record_reject()
            raise QueueFullError(
                f"Inference queue is full ({self.max_queue} waiting). Try again shortly."
            )

    def stats(self) -> dict[str, Any]:
        now = time.monotonic()
        memory_bytes = mx.get_active_memory()
        cache_bytes = mx.get_cache_memory()
        with self._cond:
            measured = self.metrics.snapshot(now)
            rows = [
                {
                    "id": r.id,
                    "generated": r.generated,
                    "max_tokens": r.params.max_tokens,
                    "admitted_at": r.timing.admitted_at,
                    "first_token_at": r.timing.first_token_at,
                }
                for r in self._active
            ]
            for r in self._prefilling:
                rows.append(
                    {
                        "id": r.id,
                        "generated": 0,
                        "max_tokens": r.params.max_tokens,
                        "state": "prefill",
                        "admitted_at": r.timing.admitted_at,
                        "first_token_at": None,
                    }
                )
            return {
                "active": len(self._active),
                "waiting": len(self._waiting),
                "prefilling": bool(self._prefilling),
                "max_batch": self.max_batch,
                "max_queue": self.max_queue,
                "rows": rows,
                "total_tokens_per_sec": measured["total_tokens_per_sec"],
                "memory_bytes": memory_bytes,
                "memory_gb": round(memory_bytes / 1e9, 2),
                "buffer_pool_bytes": cache_bytes,
                "cache_memory_gb": round(cache_bytes / 1e9, 2),
                "totals": measured["totals"],
                "ttft_histogram": measured["ttft_histogram"],
                "itl_histogram": measured["itl_histogram"],
                "prefill_pass_histogram": measured["prefill_pass_histogram"],
                "avg_ttft_ms": measured["avg_ttft_ms"],
                "avg_decode_tps": measured["avg_decode_tps"],
            }

    def _run(self) -> None:
        while not self._stopping:
            try:
                self._turn()
            except Exception:
                logger.exception("Scheduler turn failed")
                self._fail_everything(INFERENCE_FAILED)
            with self._cond:
                idle = not self._active and not self._prefilling
                if idle and not self._waiting and not self._stopping:
                    self._cond.wait(timeout=0.5)
        self._fail_everything(SHUTTING_DOWN, "shutting_down", include_waiting=True)

    def _turn(self) -> None:
        self._drop_cancelled_waiting()
        self._admit()
        if self._prefilling:
            self._emit_inflight_before_prefill()
            started = time.perf_counter()
            self._prefill_turn()
            self.metrics.record_prefill_pass(time.perf_counter() - started)
        self._decode_turn()

    def _drop_cancelled_waiting(self) -> None:
        cancelled: list[GenRequest] = []
        with self._cond:
            kept: deque[GenRequest] = deque()
            for request in self._waiting:
                (cancelled if request.cancel.is_set() else kept).append(request)
            self._waiting = kept
        for request in cancelled:
            self._finish(request, "cancelled")

    def _admit(self) -> None:
        if self._prefilling or len(self._active) >= self.max_batch:
            return
        broken: GenRequest | None = None
        with self._cond:
            if not self._waiting:
                return
            if not self._active:
                mx.reset_peak_memory()
            try:
                group = self._take_group()
            except Exception as exc:
                broken, failure = self._waiting.popleft(), exc
            else:
                self._prefilling = group
        if broken is not None:
            # outside the lock: failing a request calls its emit callback
            self._fail_prefill(broken, failure)
            return
        for request in group:
            request.timing.on_admitted()
            request.prefill = Prefill(request.prompt_ids, request.prefix_key)
        if len(group) == 1:
            try:
                self.engine.start_prefill(group[0].prefill)
            except Exception as exc:
                self._fail_prefill(group[0], exc)
                self._set_prefilling([])

    def _set_prefilling(self, requests: list[GenRequest]) -> None:
        with self._cond:  # stats() reads the list from another thread
            self._prefilling = requests

    def _prefill_budget(self) -> int:
        """Token positions one prefill pass may read. Smaller while other requests are writing,
        because they all wait for the pass."""
        return self.engine.busy_chunk_size if self._active else self.engine.prefill_chunk_size

    def _take_group(self) -> list[GenRequest]:
        """Takes waiting requests in FIFO order while they fit the free batch slots and one
        forward pass within the prefill budget (rows x longest row), and all hit
        the same cached prefix or all miss. Always takes at least one, so a prompt over the
        budget is prefilled alone in chunks. Stops the group before a later request whose
        lookup raises, so only a failing head raises and nothing is lost."""
        engine = self.engine
        budget = self._prefill_budget()
        first = self._waiting[0]
        prefix = engine.cached_prefix(first.prefix_key)
        width = engine.tokens_to_prefill(first.prompt_ids, first.prefix_key)
        free = self.max_batch - len(self._active)
        count = 1
        while count < min(free, len(self._waiting)):
            nxt = self._waiting[count]
            try:
                new_width = max(width, engine.tokens_to_prefill(nxt.prompt_ids, nxt.prefix_key))
                if (count + 1) * new_width > budget:
                    break
                if engine.cached_prefix(nxt.prefix_key) != prefix:
                    break
            except Exception:
                break
            width = new_width
            count += 1
        return [self._waiting.popleft() for _ in range(count)]

    def _prefill_turn(self) -> None:
        if len(self._prefilling) > 1:
            self._prefill_group()
            return
        request = self._prefilling[0]
        if request.cancel.is_set():
            self._cancel_prefilling(request)
            return
        try:
            if not self.engine.prefill_step(request.prefill, self._prefill_budget()):
                return
            cancelled = request.cancel.is_set()
            if not cancelled:
                self._batch.add_row(request.prefill.cache)
        except Exception as exc:
            self._fail_prefill(request, exc)
            self._set_prefilling([])
            return
        if cancelled:
            self._cancel_prefilling(request)
            return
        self._join(request)

    def _prefill_group(self) -> None:
        group = [r for r in self._prefilling if not self._finish_if_cancelled(r)]
        try:
            fits = not group or self.engine.prefill_group(
                [r.prefill for r in group], self._prefill_budget()
            )
        except Exception as exc:
            for request in group:
                self._fail_prefill(request, exc)
            self._set_prefilling([])
            return
        if not fits:
            with self._cond:
                self._waiting.extendleft(reversed(group))
                self._prefilling = []
            return
        for request in group:
            try:
                if request.cancel.is_set():
                    self._cancel_prefilling(request)
                    continue
                self._batch.add_row(request.prefill.cache)
            except Exception as exc:
                self._fail_prefill(request, exc)
                continue
            self._join(request)
        self._set_prefilling([])

    def _join(self, request: GenRequest) -> None:
        self._drop_cache(request)
        request.next_token = request.prompt_ids[-1]
        request.output = TextOutput(self.engine.tokenizer.detokenizer, request.params.stop)
        with self._cond:
            self._active.append(request)
            self._prefilling = [r for r in self._prefilling if r is not request]

    @staticmethod
    def _drop_cache(request: GenRequest) -> None:
        if request.prefill:
            request.prefill.cache = None

    def _cancel_prefilling(self, request: GenRequest) -> None:
        with self._cond:
            self._prefilling = [r for r in self._prefilling if r is not request]
        self._drop_cache(request)
        self._finish(request, "cancelled")

    def _decode_turn(self) -> None:
        if not self._active:
            return
        try:
            self._decode_pipelined()
        except Exception:
            logger.exception("decode step failed", extra={"fields": self._active_ids()})
            self._fail_everything(INFERENCE_FAILED, include_prefilling=False)

    def _decode_pipelined(self) -> None:
        """One turn of decoding, pipelined one step ahead:
        1. drop cancelled rows, 2. start step n+1 on the GPU from step n's lazy tokens,
        3. read step n's tokens and emit them while the GPU runs step n+1,
        4. drop the rows that finished in step n (their step n+1 is wasted)."""
        self._drop_rows([r for r in self._active if self._finish_if_cancelled(r)])
        if not self._active:
            return
        previous = self._inflight
        try:
            self._inflight = self._launch_step(previous)
        except Exception:
            if previous is not None and not previous.emitted:
                self._emit_step(previous)
            raise
        if previous is not None and not previous.emitted:
            self._drop_rows(self._emit_step(previous))

    def _emit_inflight_before_prefill(self) -> None:
        """A prefill chunk is slow, so tokens that are already computed go out first."""
        step = self._inflight
        if step is None or step.emitted:
            return
        try:
            self._drop_rows(self._emit_step(step))
            if self._inflight is not None:
                self._inflight.emitted = True
        except Exception:
            logger.exception("emit failed", extra={"fields": self._active_ids()})
            self._fail_everything(INFERENCE_FAILED, include_prefilling=False)

    def _active_ids(self) -> dict[str, Any]:
        return {"batch": len(self._active), "request_ids": [r.id for r in self._active]}

    def _launch_step(self, previous: InFlight | None) -> InFlight:
        rows = list(self._active)
        old = len(previous.rows) if previous else 0
        inputs = [previous.tokens.astype(mx.int32)] if previous else []
        if len(rows) > old:
            inputs.append(mx.array([r.next_token for r in rows[old:]], dtype=mx.int32))
        logits = self.engine.decode_step(self._batch, mx.concatenate(inputs))
        tokens, top5 = sample_batch(
            logits,
            [r.params.temperature for r in rows],
            [r.params.top_p for r in rows],
            [r.params.top_k for r in rows],
            any(r.debug for r in rows),
        )
        mx.async_eval(tokens, *(top5 or ()))
        return InFlight(rows, tokens, top5)

    def _read_step(self, step: InFlight) -> tuple[list[int], list | None]:
        top5 = None if step.top5 is None else (step.top5[0].tolist(), step.top5[1].tolist())
        return step.tokens.tolist(), top5

    def _emit_step(self, step: InFlight) -> list[GenRequest]:
        picked, top5 = self._read_step(step)
        finished = []
        for index, (request, token) in enumerate(zip(step.rows, picked, strict=True)):
            top5_row = None
            if top5 is not None and request.debug:
                top5_row = [
                    (i, round(p, 4)) for i, p in zip(top5[0][index], top5[1][index], strict=True)
                ]
            try:
                if self._emit_token(request, token, top5_row, len(step.rows)):
                    finished.append(request)
            except Exception:
                logger.exception("row failed", extra={"fields": {"request_id": request.id}})
                self._error(request, INFERENCE_FAILED)
                finished.append(request)
        return finished

    def _finish_if_cancelled(self, request: GenRequest) -> bool:
        cancelled = request.cancel.is_set()
        if cancelled:
            self._finish(request, "cancelled")
        return cancelled

    def _drop_rows(self, gone: list[GenRequest]) -> None:
        if not gone:
            return
        gone_ids = {id(r) for r in gone}
        indices = [i for i, r in enumerate(self._active) if id(r) not in gone_ids]
        self._batch.keep_rows(indices)
        with self._cond:
            self._active = [self._active[i] for i in indices]
        step = self._inflight
        if step is None:
            return
        flying = [i for i, r in enumerate(step.rows) if id(r) not in gone_ids]
        if not flying:
            self._inflight = None
            return
        at = mx.array(flying, dtype=mx.int32)
        top5 = None if step.top5 is None else (step.top5[0][at], step.top5[1][at])
        self._inflight = InFlight(
            [step.rows[i] for i in flying], step.tokens[at], top5, step.emitted
        )

    def _emit_token(
        self,
        request: GenRequest,
        token: int,
        top5: list[tuple[int, float]] | None,
        batch_size: int,
    ) -> bool:
        """Sends one token's text for the row. Returns True when the request finished."""
        if request.cancel.is_set():
            self._finish(request, "cancelled")
            return True
        if token in self.engine.eos_ids:
            self._finish_with_flush(request, "stop", batch_size)
            return True

        step = request.generated
        request.generated += 1
        itl_ms = request.timing.on_token(first=step == 0)
        self.metrics.record_token(itl_ms)

        text, stopped = request.output.add(token)
        if text or not stopped:
            self._emit(request, TokenEvent(text, token, step, itl_ms, batch_size, top5))
        if stopped:
            self._finish(request, "stop")
            return True
        if request.generated >= request.params.max_tokens:
            self._finish_with_flush(request, "length", batch_size)
            return True
        return False

    def _finish_with_flush(self, request: GenRequest, reason: str, batch_size: int) -> None:
        text, stopped = request.output.flush()
        if text:
            self._emit(request, TokenEvent(text, None, request.generated, 0.0, batch_size, None))
        self._finish(request, "stop" if stopped else reason)

    def _finish(self, request: GenRequest, reason: str) -> None:
        request.finished = True
        stats = self._stats_for(request)
        self.metrics.record_finish(reason, request.generated, stats)
        logger.info(
            "request finished",
            extra={"fields": {"request_id": request.id, "finish_reason": reason, **stats}},
        )
        self._emit(request, DoneEvent(reason, len(request.prompt_ids), request.generated, stats))

    def _stats_for(self, request: GenRequest) -> dict[str, Any]:
        prefill = request.prefill
        return {
            **request.timing.summary(request.generated),
            "prompt_tokens": len(request.prompt_ids),
            "cached_prefix_tokens": prefill.cached_tokens if prefill else 0,
            "prefix_cache_hit": prefill.prefix_hit if prefill else False,
            "decode_tokens": request.generated,
            "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
        }

    def _emit(self, request: GenRequest, event: Any) -> None:
        try:
            request.emit(event)
        except Exception:
            logger.exception("emit failed", extra={"fields": {"request_id": request.id}})

    def _error(self, request: GenRequest, message: str, code: str = "inference_failed") -> None:
        if request.finished:
            return
        request.finished = True
        self.metrics.record_error()
        logger.error(
            "request failed",
            extra={
                "fields": {
                    "request_id": request.id,
                    "error": code,
                    "prompt_tokens": len(request.prompt_ids),
                    "decode_tokens": request.generated,
                }
            },
        )
        self._emit(request, ErrorEvent(message, code))

    def _fail_prefill(self, request: GenRequest, exc: Exception) -> None:
        logger.error("prefill failed", exc_info=exc, extra={"fields": {"request_id": request.id}})
        self._drop_cache(request)
        self._error(request, INFERENCE_FAILED)

    def _fail_everything(
        self,
        message: str,
        code: str = "inference_failed",
        include_prefilling: bool = True,
        include_waiting: bool = False,
    ) -> None:
        with self._cond:
            victims = list(self._active)
            self._active.clear()
            if include_prefilling:
                victims.extend(self._prefilling)
                self._prefilling = []
            if include_waiting:
                victims.extend(self._waiting)
                self._waiting.clear()
        self._batch.reset()
        self._inflight = None
        for request in victims:
            self._drop_cache(request)
            self._error(request, message, code)
