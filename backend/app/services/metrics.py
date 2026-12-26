import bisect
import threading
import time
from collections import deque
from itertools import accumulate
from typing import Any

TTFT_BUCKETS_S = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)
ITL_BUCKETS_S = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)
PREFILL_BUCKETS_S = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
TOKEN_WINDOW_S = 2.0


class Histogram:
    def __init__(self, bounds_s: tuple[float, ...]) -> None:
        self.bounds_s = bounds_s
        self.counts = [0] * (len(bounds_s) + 1)
        self.sum_s = 0.0

    def observe(self, seconds: float) -> None:
        self.counts[bisect.bisect_left(self.bounds_s, seconds)] += 1
        self.sum_s += seconds

    def snapshot(self) -> dict[str, Any]:
        *cumulative, total = accumulate(self.counts)
        return {
            "le": list(self.bounds_s),
            "cumulative_counts": cumulative,
            "count": total,
            "sum_s": self.sum_s,
        }


class SchedulerMetrics:
    """Counters and windows for the scheduler. Safe to call from any thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.started_at = time.monotonic()
        self.token_times: deque[float] = deque()
        self.totals = {
            "requests": 0,
            "completed": 0,
            "rejected_429": 0,
            "cancelled": 0,
            "errors": 0,
            "tokens_generated": 0,
            "prompt_tokens_prefilled": 0,
            "prompt_tokens_cached": 0,
        }
        self.ttft = Histogram(TTFT_BUCKETS_S)
        self.itl = Histogram(ITL_BUCKETS_S)
        self.prefill_pass = Histogram(PREFILL_BUCKETS_S)
        self.recent_ttft_ms: deque[float] = deque(maxlen=50)
        self.recent_decode_tps: deque[float] = deque(maxlen=50)

    def record_request(self) -> None:
        with self._lock:
            self.totals["requests"] += 1

    def record_reject(self) -> None:
        with self._lock:
            self.totals["rejected_429"] += 1

    def record_error(self) -> None:
        with self._lock:
            self.totals["errors"] += 1

    def record_prefill_pass(self, seconds: float) -> None:
        with self._lock:
            self.prefill_pass.observe(seconds)

    def record_token(self, itl_ms: float = 0.0) -> None:
        """itl_ms is the gap since the request's previous token, already measured; 0 for the
        first token, which is not counted in the histogram."""
        now = time.monotonic()
        with self._lock:
            if itl_ms > 0:
                self.itl.observe(itl_ms / 1000.0)
            self._drop_old_token_times(now)
            self.token_times.append(now)
            self.totals["tokens_generated"] += 1

    def record_finish(self, reason: str, generated: int, stats: dict[str, Any]) -> None:
        with self._lock:
            if reason == "cancelled":
                self.totals["cancelled"] += 1
                return
            self.totals["completed"] += 1
            cached = stats["cached_prefix_tokens"]
            self.totals["prompt_tokens_cached"] += cached
            self.totals["prompt_tokens_prefilled"] += max(stats["prompt_tokens"] - cached, 0)
            if not generated:
                return
            self.ttft.observe(stats["ttft_ms"] / 1000.0)
            self.recent_ttft_ms.append(stats["ttft_ms"])
            if stats["decode_tps"] > 0:
                self.recent_decode_tps.append(stats["decode_tps"])

    def _drop_old_token_times(self, now: float) -> None:
        while self.token_times and now - self.token_times[0] > TOKEN_WINDOW_S:
            self.token_times.popleft()

    def snapshot(self, now: float) -> dict[str, Any]:
        with self._lock:
            self._drop_old_token_times(now)
            window = min(TOKEN_WINDOW_S, max(now - self.started_at, 1e-3))
            ttft = list(self.recent_ttft_ms)
            tps = list(self.recent_decode_tps)
            return {
                "total_tokens_per_sec": round(len(self.token_times) / window, 1),
                "totals": dict(self.totals),
                "ttft_histogram": self.ttft.snapshot(),
                "itl_histogram": self.itl.snapshot(),
                "prefill_pass_histogram": self.prefill_pass.snapshot(),
                "avg_ttft_ms": round(sum(ttft) / len(ttft), 1) if ttft else 0.0,
                "avg_decode_tps": round(sum(tps) / len(tps), 1) if tps else 0.0,
            }


class RequestTiming:
    """When one request was queued, admitted and produced its tokens."""

    def __init__(self) -> None:
        self.t_enqueued = time.perf_counter()
        self.t_admitted = 0.0
        self.admitted_at: float | None = None
        self.first_token_at: float | None = None
        self.t_first_token = 0.0
        self.t_last_token = 0.0
        self.itl_samples_ms: list[float] = []

    def on_admitted(self) -> None:
        self.t_admitted = time.perf_counter()
        self.admitted_at = time.time()

    def on_token(self, first: bool) -> float:
        """Records a token and returns the gap since the previous one in ms (0 for the first)."""
        now = time.perf_counter()
        if first:
            self.t_first_token = now
            self.first_token_at = time.time()
            itl_ms = 0.0
        else:
            itl_ms = round((now - self.t_last_token) * 1000.0, 1)
            self.itl_samples_ms.append(itl_ms)
        self.t_last_token = now
        return itl_ms

    def summary(self, generated: int) -> dict[str, Any]:
        end = time.perf_counter()
        samples = sorted(self.itl_samples_ms)
        tpot_ms = round(sum(samples) / len(samples), 1) if samples else 0.0
        p95_index = int(round(0.95 * (len(samples) - 1))) if samples else 0
        decoding_s = self.t_last_token - self.t_first_token
        admitted = self.t_admitted or end
        return {
            "ttft_ms": round((self.t_first_token - self.t_enqueued) * 1000.0, 1)
            if generated
            else 0.0,
            "queue_wait_ms": round((admitted - self.t_enqueued) * 1000.0, 1),
            "tpot_ms": tpot_ms,
            "p95_itl_ms": round(samples[p95_index], 1) if samples else 0.0,
            "total_ms": round((end - self.t_enqueued) * 1000.0, 1),
            "decode_tps": round((generated - 1) / decoding_s, 1)
            if generated >= 2 and decoding_s > 0
            else 0.0,
        }
