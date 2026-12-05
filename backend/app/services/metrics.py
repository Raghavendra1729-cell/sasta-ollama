import os
import threading
import time
from typing import Any

import psutil


class MetricsService:
    def __init__(self) -> None:
        self.started_at = time.time()
        self._lock = threading.Lock()
        self.total_requests = 0
        self.total_tokens_generated = 0
        self.recent_ttft_ms: list[float] = []
        self.recent_decode_tps: list[float] = []
        self._proc = psutil.Process(os.getpid())

    def record(self, req_stats: dict[str, Any]) -> None:
        with self._lock:
            self.total_requests += 1
            self.total_tokens_generated += int(req_stats.get("decode_tokens", 0))

            ttft = float(req_stats.get("ttft_ms", 0.0))
            if ttft > 0:
                self.recent_ttft_ms.append(ttft)
                self.recent_ttft_ms = self.recent_ttft_ms[-50:]

            decode_tps = float(req_stats.get("decode_tps", 0.0))
            if decode_tps > 0:
                self.recent_decode_tps.append(decode_tps)
                self.recent_decode_tps = self.recent_decode_tps[-50:]

    def snapshot(
        self,
        model_id: str,
        cache_stats: dict[str, Any],
        scheduler_stats: dict[str, Any],
    ) -> dict[str, Any]:
        with self._lock:
            avg_ttft = (
                round(sum(self.recent_ttft_ms) / len(self.recent_ttft_ms), 1)
                if self.recent_ttft_ms
                else 0.0
            )
            avg_tps = (
                round(sum(self.recent_decode_tps) / len(self.recent_decode_tps), 1)
                if self.recent_decode_tps
                else 0.0
            )
            total_requests = self.total_requests
            total_tokens = self.total_tokens_generated

        rss_gb = round(self._proc.memory_info().rss / 1e9, 2)
        return {
            "model": model_id,
            "uptime_s": round(time.time() - self.started_at, 1),
            "total_requests": total_requests,
            "total_tokens_generated": total_tokens,
            "avg_ttft_ms": avg_ttft,
            "avg_decode_tps": avg_tps,
            "process_ram_gb": rss_gb,
            "prefix_cache": cache_stats,
            "scheduler": scheduler_stats,
        }
