from typing import Any

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _metric(lines: list[str], name: str, kind: str, help_text: str, value: Any) -> None:
    lines += [f"# HELP {name} {help_text}", f"# TYPE {name} {kind}", f"{name} {value}"]


def _histogram(lines: list[str], name: str, help_text: str, hist: dict[str, Any]) -> None:
    lines += [f"# HELP {name} {help_text}", f"# TYPE {name} histogram"]
    for bound, count in zip(hist["le"], hist["cumulative_counts"], strict=True):
        lines.append(f'{name}_bucket{{le="{bound}"}} {count}')
    lines += [
        f'{name}_bucket{{le="+Inf"}} {hist["count"]}',
        f"{name}_sum {hist['sum_s']}",
        f"{name}_count {hist['count']}",
    ]


def render_metrics(
    stats: dict[str, Any] | None,
    prefix_cache: dict[str, Any] | None = None,
    build: dict[str, str] | None = None,
) -> str:
    """Prometheus text. With stats=None the model is not loaded: only the build info and
    `sasta_model_loaded 0` are written, so a scraper still gets a 200."""
    lines: list[str] = []
    labels = ",".join(f'{k}="{_escape(v)}"' for k, v in (build or {}).items())
    lines += [
        "# HELP sasta_build_info Version, model and batching mode of this server; always 1.",
        "# TYPE sasta_build_info gauge",
        f"sasta_build_info{{{labels}}} 1",
    ]
    _metric(
        lines,
        "sasta_model_loaded",
        "gauge",
        "1 when the model is loaded and requests can run, else 0.",
        0 if stats is None else 1,
    )
    if stats is None:
        return "\n".join(lines) + "\n"
    totals = stats["totals"]
    lines += [
        "# HELP sasta_requests_total Requests by outcome; rejected are the 429s.",
        "# TYPE sasta_requests_total counter",
    ]
    for status, key in (
        ("ok", "completed"),
        ("error", "errors"),
        ("cancelled", "cancelled"),
        ("rejected", "rejected_429"),
    ):
        lines.append(f'sasta_requests_total{{status="{status}"}} {totals[key]}')
    lines += [
        "# HELP sasta_rejected_requests_total Requests refused with 429, by reason.",
        "# TYPE sasta_rejected_requests_total counter",
        f'sasta_rejected_requests_total{{reason="queue_full"}} {totals["rejected_429"]}',
    ]
    _metric(
        lines,
        "sasta_tokens_generated_total",
        "counter",
        "Tokens generated; its rate is tokens per second.",
        totals["tokens_generated"],
    )
    _metric(
        lines,
        "sasta_active_requests",
        "gauge",
        "Requests decoding in the batch now.",
        stats["active"],
    )
    _metric(
        lines,
        "sasta_waiting_requests",
        "gauge",
        "Requests waiting in the queue.",
        stats["waiting"],
    )
    _metric(lines, "sasta_max_batch", "gauge", "Batch slots (MAX_BATCH).", stats["max_batch"])
    _metric(
        lines, "sasta_queue_limit", "gauge", "Queue length at which 429 starts.", stats["max_queue"]
    )
    _histogram(
        lines, "sasta_ttft_seconds", "Time from enqueue to first token.", stats["ttft_histogram"]
    )
    _histogram(
        lines,
        "sasta_inter_token_seconds",
        "Gap between two consecutive tokens of one request.",
        stats["itl_histogram"],
    )
    _histogram(
        lines,
        "sasta_prefill_pass_seconds",
        "One pass that reads prompt tokens; running requests wait for it.",
        stats["prefill_pass_histogram"],
    )
    _metric(
        lines,
        "sasta_prompt_tokens_prefilled_total",
        "counter",
        "Prompt tokens of finished requests that were run through the model.",
        totals["prompt_tokens_prefilled"],
    )
    _metric(
        lines,
        "sasta_prompt_tokens_cached_total",
        "counter",
        "Prompt tokens of finished requests skipped because the prefix cache had them.",
        totals["prompt_tokens_cached"],
    )
    _metric(lines, "sasta_memory_bytes", "gauge", "MLX active memory now.", stats["memory_bytes"])
    _metric(
        lines,
        "sasta_buffer_pool_bytes",
        "gauge",
        "Freed arrays MLX keeps for reuse now, on top of the active memory.",
        stats["buffer_pool_bytes"],
    )
    if prefix_cache is not None:
        _metric(
            lines,
            "sasta_prefix_cache_hits_total",
            "counter",
            "Prefix-cache lookups that found the prefix.",
            prefix_cache["hits"],
        )
        _metric(
            lines,
            "sasta_prefix_cache_misses_total",
            "counter",
            "Prefix-cache lookups that did not find the prefix.",
            prefix_cache["misses"],
        )
        _metric(
            lines,
            "sasta_prefix_cache_entries",
            "gauge",
            "Prefixes held in the cache now.",
            prefix_cache["entries"],
        )
        _metric(
            lines,
            "sasta_prefix_cache_bytes",
            "gauge",
            "Memory held by the prefix cache now.",
            prefix_cache["memory_bytes"],
        )
    return "\n".join(lines) + "\n"
