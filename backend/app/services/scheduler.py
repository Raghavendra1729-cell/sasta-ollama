import asyncio
import logging
import queue
import threading
from dataclasses import dataclass
from typing import Any, Optional

from app.services.engine import LocalEngine

logger = logging.getLogger("sasta_ollama.scheduler")


class QueueFullError(Exception):
    pass


@dataclass
class _Job:
    params: dict[str, Any]
    loop: asyncio.AbstractEventLoop
    out_queue: asyncio.Queue
    cancel_event: threading.Event


class InferenceScheduler:
    """Serializes MLX GPU inference on one worker thread with a bounded FIFO queue."""

    def __init__(self, engine: LocalEngine, max_queue_size: int = 4) -> None:
        self.engine = engine
        self.max_queue_size = max_queue_size
        self._queue: queue.Queue[Optional[_Job]] = queue.Queue(maxsize=max_queue_size)
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        self.in_flight = 0
        self.rejected_429 = 0
        self.cancelled = 0

        self._worker = threading.Thread(target=self._run_loop, name="mlx-gpu-worker", daemon=True)
        self._worker.start()

    def submit(
        self,
        params: dict[str, Any],
        loop: asyncio.AbstractEventLoop,
    ) -> tuple[asyncio.Queue, threading.Event]:
        out_queue: asyncio.Queue = asyncio.Queue()
        cancel_event = threading.Event()
        job = _Job(params=params, loop=loop, out_queue=out_queue, cancel_event=cancel_event)
        try:
            self._queue.put_nowait(job)
        except queue.Full as exc:
            with self._lock:
                self.rejected_429 += 1
            raise QueueFullError(
                f"Inference queue is full ({self.max_queue_size} waiting). Try again shortly."
            ) from exc
        return out_queue, cancel_event

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if job is None:
                break

            if job.cancel_event.is_set():
                with self._lock:
                    self.cancelled += 1
                job.loop.call_soon_threadsafe(job.out_queue.put_nowait, None)
                self._queue.task_done()
                continue

            with self._lock:
                self.in_flight = 1
            try:
                for event in self.engine.stream_generate(
                    **job.params, cancel_event=job.cancel_event
                ):
                    if event.get("finish_reason") == "cancelled":
                        with self._lock:
                            self.cancelled += 1
                    job.loop.call_soon_threadsafe(job.out_queue.put_nowait, event)
            except Exception as exc:
                logger.exception("Inference failed on GPU worker")
                job.loop.call_soon_threadsafe(job.out_queue.put_nowait, {"error": str(exc)})
            finally:
                with self._lock:
                    self.in_flight = 0
                job.loop.call_soon_threadsafe(job.out_queue.put_nowait, None)
                self._queue.task_done()

    def shutdown(self) -> None:
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._worker.join(timeout=2.0)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "in_flight": self.in_flight,
                "queue_depth": self._queue.qsize(),
                "max_queue_size": self.max_queue_size,
                "rejected_429": self.rejected_429,
                "cancelled": self.cancelled,
            }
