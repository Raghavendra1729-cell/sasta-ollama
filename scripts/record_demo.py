"""Records what the demo and the Load page play: the same 8 users with batching on and with
batching off, and one Playground answer with the five most likely tokens of every step."""

import argparse
import asyncio
import contextlib
import json
import time
from datetime import datetime
from pathlib import Path

import httpx
from loadtest import (
    fetch_stats,
    load_questions,
    load_tokenizer,
    machine_info,
    parse_stream_line,
    percentile,
    run_command,
)
from quiet_mac import require_quiet_mac
from servers import MODEL, ROOT, answered, asker, cool_down, running, sasta, single_user_speed

USERS = 8
INTERVAL_S = 0.25
FAILED_POLLS = 0.05
PROMPT = "Explain in two sentences why a hash map lookup is fast."
# The settings a visitor of the Playground starts with.
SAMPLING = {"temperature": 0.7, "top_k": 40, "top_p": 0.9, "max_tokens": 256}


def lane_stats(stats):
    row_keys = ("id", "generated", "state")
    return {
        **{key: stats[key] for key in ("waiting", "max_batch", "max_queue", "batching")},
        "rows": [{key: row[key] for key in row_keys if key in row} for row in stats["rows"]],
        "totals": {"rejected_429": stats["totals"]["rejected_429"]},
    }


async def record_run(ask, fetch, questions_by_user, max_tokens):
    """Every user asks one question after the other. Times are in ms since the first question."""
    requests = []
    frames = [{"t": 0, "stats": lane_stats(await fetch())}]
    done = asyncio.Event()
    started = time.perf_counter()

    def clock():
        return round((time.perf_counter() - started) * 1000)

    async def poll():
        while not done.is_set():
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(done.wait(), INTERVAL_S)
            stats = await fetch()
            frames.append({"t": clock(), "stats": stats and lane_stats(stats)})

    async def user(number):
        for question in questions_by_user[number]:
            sent = clock()
            record = await ask(question, max_tokens)
            if not answered(record):
                raise SystemExit(f"a request failed: {record['error'] or record['status']}")
            requests.append(
                {
                    "user": number,
                    "sent": sent,
                    "first_token": sent + round(record["ttft_ms"]),
                    "done": clock(),
                    "tokens": record["completion_tokens"],
                }
            )

    poller = asyncio.create_task(poll())
    try:
        await asyncio.gather(*(user(number) for number in range(len(questions_by_user))))
    finally:
        done.set()
        await poller
    return requests, frames


def check_run(batching, frames, users):
    """The picture only makes its point when the batch was full, or the queue."""
    seen = [f["stats"] for f in frames if f["stats"]]
    if len(frames) - len(seen) > FAILED_POLLS * len(frames):
        raise SystemExit(f"{len(frames) - len(seen)} of {len(frames)} polls failed")
    if batching == "on" and max(len(s["rows"]) for s in seen) < users:
        raise SystemExit(f"the server never ran {users} requests at once")
    if batching == "off" and max(s["waiting"] for s in seen) < users - 1:
        raise SystemExit("the queue was never full of waiting users")


async def record_answer(client, url):
    body = {
        "messages": [{"role": "user", "content": PROMPT}],
        "stream": True,
        "debug": True,
        **SAMPLING,
    }
    steps, stats, finish = [], None, None
    async with client.stream("POST", f"{url}/chat/completions", json=body) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            chunk = parse_stream_line(line) or {}
            info = chunk.get("sasta") or {}
            stats = info.get("stats", stats)
            for choice in chunk.get("choices") or []:
                finish = choice.get("finish_reason") or finish
                text = choice["delta"].get("content")
                if text:
                    kept = {key: info[key] for key in ("itl_ms", "batch_size", "top5")}
                    steps.append({"text": text, **kept})
    if finish != "stop":
        raise SystemExit(f"the answer was cut off (finish reason {finish})")
    return {
        "prompt": PROMPT,
        "sampling": SAMPLING,
        "steps": steps,
        "stats": stats,
        "finish": finish,
    }


def this_machine():
    report = json.loads(run_command("system_profiler", "-json", "SPHardwareDataType"))
    return {
        "name": report["SPHardwareDataType"][0]["machine_name"],
        "memory_gb": int(run_command("sysctl", "-n", "hw.memsize")) // 2**30,
        **machine_info(),
    }


def describe(name, requests):
    served = max(r["done"] for r in requests) / 1000
    tokens = sum(r["tokens"] for r in requests)
    first = percentile([r["first_token"] - r["sent"] for r in requests], 50) / 1000
    print(
        f"{name}: everybody served after {served:.1f} s, {tokens / served:.1f} tokens per second, "
        f"median first token {first:.1f} s"
    )


async def record_all(each, max_tokens):
    about = {
        "recorded_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "machine": this_machine(),
        "model": MODEL,
    }
    questions = load_questions(ROOT / "bench" / "questions.txt")
    by_user = [questions[number * each : (number + 1) * each] for number in range(USERS)]
    tokenizer = load_tokenizer(MODEL)
    files = {}
    normal = None
    async with httpx.AsyncClient(timeout=httpx.Timeout(120, connect=10)) as client:
        for batching in ("on", "off"):
            server = sasta(batching)
            ask = asker(client, server, tokenizer)
            async with running(server, ask):
                if normal is None:
                    normal = await single_user_speed(ask)
                    files["answer"] = {
                        "format": 1,
                        **about,
                        **await record_answer(client, server.url),
                    }
                before = await cool_down(ask, normal, 10)
                requests, frames = await record_run(
                    ask, lambda url=server.url: fetch_stats(client, url), by_user, max_tokens
                )
            check_run(batching, frames, USERS)
            files[f"batching-{batching}"] = {
                "format": 2,
                "batching": batching,
                **about,
                "load": {"users": USERS, "requests_per_user": each, "max_tokens": max_tokens},
                "before": before,
                "interval_ms": round(INTERVAL_S * 1000),
                "requests": requests,
                "frames": frames,
            }
            describe(f"batching {batching}", requests)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trial", metavar="DIR", help="a short try without the quiet check, written to DIR"
    )
    args = parser.parse_args()
    if args.trial:
        out, each, max_tokens = Path(args.trial), 1, 48
    else:
        require_quiet_mac()
        out, each, max_tokens = ROOT / "frontend" / "src" / "data" / "recordings", 3, 128
    files = asyncio.run(record_all(each, max_tokens))
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        path = out / f"{name}.json"
        path.write_text(json.dumps(data, separators=(",", ":")))
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
