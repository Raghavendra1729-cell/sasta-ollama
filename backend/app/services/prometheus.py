from typing import Any

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def render_metrics(stats: dict[str, Any]) -> str:
    totals = stats["totals"]
    ttft = stats["ttft_histogram"]
    lines = ["# TYPE sasta_requests_total counter"]
    for status, key in (
        ("ok", "completed"),
        ("error", "errors"),
        ("cancelled", "cancelled"),
        ("rejected", "rejected_429"),
    ):
        lines.append(f'sasta_requests_total{{status="{status}"}} {totals[key]}')
    lines += [
        "# TYPE sasta_tokens_generated_total counter",
        f"sasta_tokens_generated_total {totals['tokens_generated']}",
        "# TYPE sasta_active_requests gauge",
        f"sasta_active_requests {stats['active']}",
        "# TYPE sasta_waiting_requests gauge",
        f"sasta_waiting_requests {stats['waiting']}",
        "# TYPE sasta_ttft_seconds histogram",
    ]
    for bound, count in zip(ttft["le"], ttft["cumulative_counts"], strict=True):
        lines.append(f'sasta_ttft_seconds_bucket{{le="{bound}"}} {count}')
    lines += [
        f'sasta_ttft_seconds_bucket{{le="+Inf"}} {ttft["count"]}',
        f"sasta_ttft_seconds_sum {ttft['sum_s']}",
        f"sasta_ttft_seconds_count {ttft['count']}",
        "# TYPE sasta_memory_bytes gauge",
        f"sasta_memory_bytes {stats['memory_bytes']}",
    ]
    return "\n".join(lines) + "\n"
