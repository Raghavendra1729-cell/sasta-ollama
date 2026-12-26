import argparse
import asyncio
import hashlib
import json
import os
import platform
import random
import re
import subprocess
import time
from datetime import datetime
from importlib import metadata
from itertools import pairwise
from pathlib import Path

import httpx

DEFAULT_URL = "http://127.0.0.1:8000/v1"
WARMUP_PROMPT = "Name three common uses of a hash map."
LONG_HEAD = "Here are questions from my notes:"
LONG_TAIL = "Pick one of them and answer it briefly."
SCENARIOS = ("distinct", "shared-system", "long-burst")
MIN_SAMPLES = {95: 20, 99: 100}
SYSTEM_PROMPT = (
    "You are a patient tutor for first and second year computer science students. "
    "Answer the question the student asks, using plain language and short sentences. "
    "Start with a direct answer in one or two sentences. If a longer explanation helps, "
    "follow it with a small worked example or a short list of steps. Define any technical "
    "term the first time you use it, and prefer concrete examples over abstract statements. "
    "When a question has more than one reasonable answer, say so and give the most common "
    "one first. If the question is unclear, state the assumption you are making before you "
    "answer. Do not invent facts, library names or function names. If you are not sure "
    "about something, say that you are not sure instead of guessing. Keep code snippets "
    "short, correct and in the language the student used. Do not repeat the question back, "
    "do not add greetings or closing remarks, and do not use more words than the answer "
    "needs. Use plain text without headings, so the answer reads well in a chat window."
)


class QuestionsExhausted(Exception):
    pass


def normalize_url(url):
    """Accept http://host:port and http://host:port/v1 and always return the /v1 form."""
    url = url.rstrip("/")
    return url if url.endswith("/v1") else url + "/v1"


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, -(-p * len(ordered) // 100))
    return ordered[int(rank) - 1]


def percentile_if_enough(values, p):
    if len(values) < MIN_SAMPLES.get(p, 1):
        return None
    return percentile(values, p)


def parse_stream_line(line):
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return None


def load_questions(path):
    try:
        lines = Path(path).read_text().splitlines()
    except OSError as error:
        raise SystemExit(f"cannot read questions file {path}: {error}") from error
    return [line.strip() for line in lines if line.strip()]


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def question_lengths(tokenizer, questions):
    return [len(tokenizer.encode(q, add_special_tokens=False)) for q in questions]


def build_long_prompt(questions, lengths, request_no, target_tokens):
    order = list(range(len(questions)))
    random.Random(request_no).shuffle(order)
    parts = [LONG_HEAD]
    total = 0
    for index in order:
        parts.append("- " + questions[index])
        total += lengths[index]
        if total >= target_tokens:
            return "\n".join(parts) + "\n\n" + LONG_TAIL
    raise ValueError(f"all {len(order)} questions are {total} tokens, below {target_tokens}")


class Allocator:
    def __init__(self, questions, scenario, lengths, long_tokens):
        self.questions = questions
        self.scenario = scenario
        self.lengths = lengths
        self.long_tokens = long_tokens
        self.next_question = 0
        self.next_request = 0
        self.exhausted = False

    def next_messages(self):
        request_no = self.next_request
        if self.scenario == "long-burst":
            text = build_long_prompt(self.questions, self.lengths, request_no, self.long_tokens)
        else:
            if self.next_question >= len(self.questions):
                self.exhausted = True
                raise QuestionsExhausted(f"all {len(self.questions)} questions are used")
            text = self.questions[self.next_question]
            self.next_question += 1
        self.next_request += 1
        return request_no, scenario_messages(self.scenario, text)

    def take(self, count):
        return [self.next_messages() for _ in range(count)]


def scenario_messages(scenario, text):
    messages = [{"role": "user", "content": text}]
    if scenario == "shared-system":
        messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
    return messages


def questions_needed(scenario, user_counts, requests_per_user, runs):
    if scenario == "long-burst":
        return 0
    return sum(user_counts) * requests_per_user * runs


def check_questions(args, questions, user_counts, lengths):
    if not questions:
        raise SystemExit(f"no questions in {args.questions}")
    if len(set(questions)) != len(questions):
        raise SystemExit(f"{args.questions} has duplicate lines, every question must be distinct")
    if args.scenario == "long-burst":
        if sum(lengths) < args.long_tokens:
            raise SystemExit(
                f"all {len(questions)} questions are {sum(lengths)} tokens, "
                f"below --long-tokens {args.long_tokens}"
            )
        return
    need = questions_needed(args.scenario, user_counts, args.requests_per_user, args.runs)
    if args.duration == 0 and need > len(questions):
        raise SystemExit(
            f"these settings need {need} questions "
            f"(sum of users {sum(user_counts)} x {args.requests_per_user} requests x "
            f"{args.runs} runs) but {args.questions} has {len(questions)}"
        )


def derive_timing(chunk_times, tokens):
    gaps = [(b - a) * 1000 for a, b in pairwise(chunk_times)]
    span = chunk_times[-1] - chunk_times[0] if chunk_times else 0
    return {
        "chunk_ms": [round(t * 1000, 1) for t in chunk_times],
        "decode_tok_s": (tokens - 1) / span if tokens >= 2 and span > 0 else None,
        "itl_p50_ms": percentile(gaps, 50),
        "itl_max_ms": max(gaps) if gaps else None,
    }


def derive_label(stats, scenario):
    base = "openai-server"
    if isinstance(stats, dict) and "batching" in stats:
        base = f"sasta-batching-{stats['batching']}"
    return f"{base}-{scenario}"


class FakeTokenizer:
    def encode(self, text, add_special_tokens=True):
        return text.split()


class FakeResponse:
    def __init__(self, lines, status_code=200):
        self.status_code = status_code
        self.lines = lines

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def aiter_lines(self):
        for line in self.lines:
            yield line


class FakeClient:
    def __init__(self, lines, status_code=200):
        self.response = FakeResponse(lines, status_code)

    def stream(self, method, url, json=None):
        return self.response


def fake_request(lines, status_code=200):
    client = FakeClient(lines, status_code)
    return asyncio.run(send_request(client, "u", "m", [], 8, 0, FakeTokenizer()))


def delta(text):
    return "data: " + json.dumps({"choices": [{"delta": {"content": text}}]})


def self_test():
    values = [15, 20, 35, 40, 50]
    assert percentile(values, 50) == 35
    assert percentile(values, 95) == 50
    assert percentile(values, 99) == 50
    assert percentile([7], 99) == 7
    assert percentile([], 50) is None
    assert percentile(list(range(1, 101)), 95) == 95
    assert percentile_if_enough(list(range(19)), 95) is None
    assert percentile_if_enough(list(range(20)), 95) == 18
    assert percentile_if_enough(list(range(99)), 99) is None
    assert percentile_if_enough(list(range(100)), 99) == 98
    assert percentile_if_enough([4], 50) == 4
    assert percentile_if_enough([], 50) is None
    assert parse_stream_line("") is None
    assert parse_stream_line("data: [DONE]") is None
    assert parse_stream_line(": keep-alive") is None
    assert parse_stream_line('data: {"a": 1}') == {"a": 1}
    usage = parse_stream_line('data: {"choices": [], "usage": {"completion_tokens": 9}}')
    assert usage["usage"]["completion_tokens"] == 9
    for given in ("http://h:8080", "http://h:8080/", "http://h:8080/v1", "http://h:8080/v1/"):
        assert normalize_url(given) == "http://h:8080/v1"
    assert stats_url(normalize_url("http://h:8080")) == "http://h:8080/v1/stats"

    questions = [f"question number {i} about topic {i * 7}?" for i in range(30)]
    pool = Allocator(questions[:3], "distinct", None, 0)
    seen = []
    for _ in range(3):
        request_no, messages = pool.next_messages()
        seen.append(messages[-1]["content"])
        assert messages == [{"role": "user", "content": seen[-1]}]
    assert seen == questions[:3]
    try:
        pool.next_messages()
        raise AssertionError("expected exhaustion")
    except QuestionsExhausted as error:
        assert "3 questions" in str(error)
    assert pool.exhausted
    shared = Allocator(questions, "shared-system", None, 0)
    messages = shared.next_messages()[1]
    assert [m["role"] for m in messages] == ["system", "user"]
    assert questions_needed("distinct", [1, 2, 4], 3, 2) == 42
    assert questions_needed("long-burst", [5, 8], 1, 3) == 0

    lengths = question_lengths(FakeTokenizer(), questions)
    first = build_long_prompt(questions, lengths, 0, 100)
    assert first == build_long_prompt(questions, lengths, 0, 100)
    assert first != build_long_prompt(questions, lengths, 1, 100)
    assert len(FakeTokenizer().encode(first)) >= 100
    assert first.startswith(LONG_HEAD) and first.endswith(LONG_TAIL)
    burst = Allocator(questions, "long-burst", lengths, 100)
    numbers = [burst.next_messages()[0] for _ in range(4)]
    assert numbers == [0, 1, 2, 3] and burst.next_question == 0
    try:
        build_long_prompt(questions, lengths, 0, 10000)
        raise AssertionError("expected too short")
    except ValueError:
        pass

    def settings(**over):
        base = {"scenario": "distinct", "questions": "q.txt", "long_tokens": 100}
        return argparse.Namespace(
            **{**base, "requests_per_user": 3, "runs": 3, "duration": 0, **over}
        )

    check_questions(settings(requests_per_user=1, runs=1), questions, [10, 20], lengths)
    for bad, message in (
        (settings(), "need 63"),
        (settings(), "no questions"),
        (settings(scenario="long-burst", long_tokens=99999), "below"),
    ):
        pool_qs = (
            [] if message == "no questions" else questions[:7] if "need" in message else questions
        )
        try:
            check_questions(bad, pool_qs, [3, 4], lengths)
            raise AssertionError(message)
        except SystemExit as error:
            assert message in str(error)
    try:
        check_questions(settings(), ["a", "a"], [1], [1, 1])
        raise AssertionError("duplicates")
    except SystemExit as error:
        assert "duplicate" in str(error)

    timing = derive_timing([0.5, 0.6, 0.8, 1.5], 4)
    assert timing["chunk_ms"] == [500, 600, 800, 1500]
    assert abs(timing["decode_tok_s"] - 3.0) < 1e-9
    assert round(timing["itl_p50_ms"]) == 200
    assert round(timing["itl_max_ms"]) == 700
    assert derive_timing([0.5], 1)["decode_tok_s"] is None
    assert derive_timing([], 0)["itl_max_ms"] is None

    assert derive_label({"batching": "on"}, "distinct") == "sasta-batching-on-distinct"
    assert derive_label({"batching": "off"}, "long-burst") == "sasta-batching-off-long-burst"
    assert derive_label({"memory_gb": 1}, "distinct") == "openai-server-distinct"
    assert derive_label(None, "shared-system") == "openai-server-shared-system"

    good = fake_request([delta("a b "), "data: null", delta("c "), delta("d e f"), "data: [DONE]"])
    assert good["error"] is None and good["completion_tokens"] == 6
    assert len(good["chunk_ms"]) == 3
    broken = fake_request([delta("a"), 'data: {"error": {"message": "boom"}}'])
    assert broken["error"] == "boom"
    nulled = fake_request(['data: {"choices": [{"delta": null}]}', delta("x")])
    assert nulled["error"] is None and nulled["completion_tokens"] == 1
    assert fake_request([], 429)["rate_limited"]
    assert fake_request(['data: {"choices": []}'])["error"] == "no content"
    records = [good, broken, fake_request([], 429)]
    summary = summarize(records, [{"t": 0, "memory_gb": 2.5}], 2.0)
    assert (summary["ok"], summary["errors"], summary["rate_limited"]) == (1, 1, 1)
    assert summary["ttft_p95"] is None and summary["total_tok_s"] == 3.0
    assert summary["max_sampled_active_memory_gb"] == 2.5
    assert summary["itl_max"] == max(b - a for a, b in pairwise(good["chunk_ms"]))
    print("self-test ok")


def load_tokenizer(name):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(name, local_files_only=True)
    except Exception as error:
        raise SystemExit(
            f"cannot load tokenizer '{name}' from the local cache ({type(error).__name__}); "
            "pass --tokenizer with a cached model id"
        ) from error


def error_text(error):
    if isinstance(error, dict):
        return str(error.get("message") or error)
    return str(error)


async def send_request(client, url, model, messages, max_tokens, temperature, tokenizer):
    body = {
        "model": model,
        "messages": messages,
        "stream": True,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream_options": {"include_usage": True},
    }
    record = {
        "status": None,
        "rate_limited": False,
        "error": None,
        "ttft_ms": None,
        "completion_tokens": 0,
        "server_completion_tokens": None,
        "finish_reason": None,
        "chunk_ms": [],
        "decode_tok_s": None,
        "itl_p50_ms": None,
        "itl_max_ms": None,
    }
    start = time.perf_counter()
    arrivals = []
    pieces = []
    try:
        async with client.stream("POST", f"{url}/chat/completions", json=body) as response:
            record["status"] = response.status_code
            if response.status_code == 429:
                record["rate_limited"] = True
                return record
            if response.status_code != 200:
                record["error"] = f"http {response.status_code}"
                return record
            async for line in response.aiter_lines():
                chunk = parse_stream_line(line)
                if not isinstance(chunk, dict):
                    continue
                if chunk.get("error"):
                    record["error"] = error_text(chunk["error"])
                    return record
                if chunk.get("usage"):
                    record["server_completion_tokens"] = chunk["usage"].get("completion_tokens")
                for choice in chunk.get("choices") or []:
                    if choice.get("finish_reason"):
                        record["finish_reason"] = choice["finish_reason"]
                    content = (choice.get("delta") or {}).get("content")
                    if content:
                        arrivals.append(time.perf_counter() - start)
                        pieces.append(content)
    except httpx.HTTPError as error:
        record["error"] = type(error).__name__
        return record
    if not arrivals:
        record["error"] = "no content"
        return record
    tokens = len(tokenizer.encode("".join(pieces), add_special_tokens=False))
    record["completion_tokens"] = tokens
    record["ttft_ms"] = arrivals[0] * 1000
    record.update(derive_timing(arrivals, tokens))
    return record


def stats_url(url):
    return f"{url}/stats"


async def fetch_stats(client, url):
    try:
        response = await client.get(stats_url(url), timeout=2)
        if response.status_code == 200:
            return response.json()
    except (httpx.HTTPError, ValueError):
        pass
    return None


async def sample_stats(client, url, interval, samples, stop):
    while not stop.is_set():
        data = await fetch_stats(client, url)
        if isinstance(data, dict) and "memory_gb" in data:
            samples.append({"t": time.perf_counter(), **data})
        try:
            await asyncio.wait_for(stop.wait(), interval)
        except TimeoutError:
            pass


async def run_level(client, args, model, tokenizer, allocator, users, prebuilt=None, soak=None):
    records = []
    samples = []
    stop = asyncio.Event()
    sampler = asyncio.create_task(
        sample_stats(client, args.url, 2.0 if soak else 0.5, samples, stop)
    )

    async def worker(index):
        sent = 0
        while True:
            if prebuilt is not None:
                if sent >= len(prebuilt[index]):
                    return
                request_no, messages = prebuilt[index][sent]
            else:
                if time.perf_counter() >= deadline:
                    return
                try:
                    request_no, messages = allocator.next_messages()
                except QuestionsExhausted:
                    return
            record = await send_request(
                client, args.url, model, messages, args.max_tokens, args.temperature, tokenizer
            )
            record["request_no"] = request_no
            records.append(record)
            sent += 1

    started = time.perf_counter()
    deadline = started + (soak or 0)
    await asyncio.gather(*(worker(i) for i in range(users)))
    wall = time.perf_counter() - started
    stop.set()
    await sampler
    return records, samples, wall


def summarize(records, samples, wall):
    ok = [r for r in records if r["status"] == 200 and r["error"] is None]
    ttfts = [r["ttft_ms"] for r in ok]
    rates = [r["decode_tok_s"] for r in ok if r["decode_tok_s"] is not None]
    gaps = [b - a for r in ok for a, b in pairwise(r["chunk_ms"])]
    memory = [s["memory_gb"] for s in samples]
    return {
        "ok": len(ok),
        "errors": sum(1 for r in records if r["error"] is not None),
        "rate_limited": sum(1 for r in records if r["rate_limited"]),
        "ttft_p50": percentile(ttfts, 50),
        "ttft_min": min(ttfts) if ttfts else None,
        "ttft_max": max(ttfts) if ttfts else None,
        "ttft_p95": percentile_if_enough(ttfts, 95),
        "ttft_p99": percentile_if_enough(ttfts, 99),
        "itl_samples": len(gaps),
        "itl_p50": percentile(gaps, 50),
        "itl_p95": percentile_if_enough(gaps, 95),
        "itl_p99": percentile_if_enough(gaps, 99),
        "itl_max": max(gaps) if gaps else None,
        "tok_s_p50": percentile(rates, 50),
        "total_tok_s": sum(r["completion_tokens"] for r in ok) / wall if wall else 0,
        "max_sampled_active_memory_gb": max(memory) if memory else None,
        "wall_s": wall,
    }


def run_command(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def machine_info():
    versions = {}
    for package in ("mlx", "mlx-lm", "transformers"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    power = run_command("pmset", "-g", "batt").splitlines()
    return {
        "cpu": run_command("sysctl", "-n", "machdep.cpu.brand_string") or platform.machine(),
        "macos": run_command("sw_vers", "-productVersion"),
        "power": power[0] if power else None,
        "load_average": [round(x, 2) for x in os.getloadavg()],
        **versions,
    }


def fmt(value, digits=0):
    return "" if value is None else f"{value:.{digits}f}"


TABLE_COLUMNS = [
    ("TTFT p50 ms", "ttft_p50", 0),
    ("TTFT p95 ms", "ttft_p95", 0),
    ("TTFT p99 ms", "ttft_p99", 0),
    ("TTFT max ms", "ttft_max", 0),
    ("ITL p50 ms", "itl_p50", 0),
    ("ITL p95 ms", "itl_p95", 0),
    ("ITL p99 ms", "itl_p99", 0),
    ("ITL max gap ms", "itl_max", 0),
    ("tok/s per req p50", "tok_s_p50", 1),
    ("total tok/s", "total_tok_s", 1),
    ("max sampled mem GB", "max_sampled_active_memory_gb", 2),
]


def print_table(rows):
    columns = [c for c in TABLE_COLUMNS if any(r["summary"][c[1]] is not None for r in rows)]
    names = ["users", "ok", "errors", "429s"] + [c[0] for c in columns] + ["total tok/s min-max"]
    print("| " + " | ".join(names) + " |")
    print("|" + "---|" * len(names))
    for row in rows:
        s = row["summary"]
        cells = [row["users"], s["ok"], s["errors"], s["rate_limited"]]
        cells += [fmt(s[key], digits) for _, key, digits in columns]
        cells.append(f"{fmt(row['spread'][0], 1)}-{fmt(row['spread'][1], 1)}")
        print("| " + " | ".join(str(c) for c in cells) + " |")
    print(
        f"\np95 needs {MIN_SAMPLES[95]} samples and p99 {MIN_SAMPLES[99]}; "
        "columns that no level could fill are left out. ITL is between SSE chunks."
    )


def print_burst_ttfts(rows):
    for row in rows:
        for number, run in enumerate(row["runs"], 1):
            ttfts = sorted(round(r["ttft_ms"]) for r in run["requests"] if r["ttft_ms"])
            print(f"users {row['users']} run {number} TTFT ms sorted: {ttfts}")


def compact_numbers(text):
    def join(match):
        return "[" + re.sub(r"\s+", " ", match.group(1)) + "]"

    return re.sub(r"\[\s*(-?[\d.]+(?:,\s*-?[\d.]+)*)\s*\]", join, text)


def write_result(args, model, label, tokenizer_name, payload):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        "url": args.url,
        "model": model,
        "scenario": args.scenario,
        "questions_sha256": file_hash(args.questions),
        "tokenizer": tokenizer_name,
        "users": args.users,
        "requests_per_user": args.requests_per_user,
        "runs": args.runs,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "duration": args.duration,
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "machine": machine_info(),
    }
    if args.scenario == "long-burst":
        settings["long_tokens"] = args.long_tokens
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"{label}-{stamp}.json"
    text = json.dumps({"label": label, "settings": settings, **payload}, indent=1)
    path.write_text(compact_numbers(text))
    print(f"\nwrote {path}")


async def warm_up(client, args, model, tokenizer):
    messages = scenario_messages(args.scenario, WARMUP_PROMPT)
    record = await send_request(client, args.url, model, messages, 8, args.temperature, tokenizer)
    if record["status"] != 200 or record["error"]:
        reason = record["error"] or f"http {record['status']}"
        raise SystemExit(f"warm-up request failed: {reason}")


async def run_levels(client, args, model, tokenizer, allocator, user_counts, label, tok_name):
    await warm_up(client, args, model, tokenizer)
    rows = []
    for users in user_counts:
        runs = []
        for _ in range(args.runs):
            prebuilt = [allocator.take(args.requests_per_user) for _ in range(users)]
            records, samples, wall = await run_level(
                client, args, model, tokenizer, allocator, users, prebuilt=prebuilt
            )
            runs.append({"summary": summarize(records, samples, wall), "requests": records})
        ordered = sorted(runs, key=lambda r: r["summary"]["total_tok_s"])
        totals = [r["summary"]["total_tok_s"] for r in ordered]
        median = ordered[(len(ordered) - 1) // 2]
        rows.append(
            {
                "users": users,
                "summary": median["summary"],
                "spread": (totals[0], totals[-1]),
                "runs": runs,
            }
        )
    print_table(rows)
    if args.scenario == "long-burst":
        print()
        print_burst_ttfts(rows)
    write_result(args, model, label, tok_name, {"levels": rows})


async def run_soak(client, args, model, tokenizer, allocator, user_counts, label, tok_name):
    users = user_counts[0]
    await warm_up(client, args, model, tokenizer)
    records, samples, wall = await run_level(
        client, args, model, tokenizer, allocator, users, soak=args.duration
    )
    summary = summarize(records, samples, wall)
    memory = [s["memory_gb"] for s in samples]
    print(f"users {users}, {wall:.0f} s")
    print(
        f"requests ok {summary['ok']}, errors {summary['errors']}, 429s {summary['rate_limited']}"
    )
    print(f"total tok/s {summary['total_tok_s']:.1f}")
    if memory:
        print(f"memory_gb first {memory[0]:.2f}, max {max(memory):.2f}, last {memory[-1]:.2f}")
    else:
        print("memory_gb not available from this server")
    if allocator.exhausted:
        print("the question set ran out, so the soak ended before the duration")
    start = samples[0]["t"] if samples else 0
    series = [{"t": s["t"] - start, "memory_gb": s["memory_gb"]} for s in samples]
    payload = {
        "summary": summary,
        "questions_exhausted": allocator.exhausted,
        "memory_series": series,
        "requests": records,
    }
    write_result(args, model, label, tok_name, payload)


def auth_headers():
    secret = os.environ.get("SHARED_SECRET")
    return {"X-Shared-Secret": secret} if secret else {}


def model_id_from(response, url):
    if response.status_code == 401:
        raise SystemExit(f"{url}/models answered 401; set SHARED_SECRET to the server's secret")
    try:
        return response.json()["data"][0]["id"]
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise SystemExit(
            f"cannot read the model list from {url}/models ({type(error).__name__}); "
            "check --url, it should look like http://127.0.0.1:8000/v1"
        ) from error


async def first_model_id(client, url):
    try:
        response = await client.get(f"{url}/models")
    except httpx.HTTPError as error:
        raise SystemExit(
            f"cannot read the model list from {url}/models ({type(error).__name__}); "
            "check --url, it should look like http://127.0.0.1:8000/v1"
        ) from error
    return model_id_from(response, url)


async def main_async(args):
    user_counts = [int(u) for u in args.users.split(",")]
    questions = load_questions(args.questions)
    timeout = httpx.Timeout(None, connect=10)
    async with httpx.AsyncClient(timeout=timeout, headers=auth_headers()) as client:
        model = args.model
        if model is None:
            model = await first_model_id(client, args.url)
        tok_name = args.tokenizer or model
        tokenizer = load_tokenizer(tok_name)
        lengths = question_lengths(tokenizer, questions)
        check_questions(args, questions, user_counts, lengths)
        allocator = Allocator(questions, args.scenario, lengths, args.long_tokens)
        label = args.label or derive_label(await fetch_stats(client, args.url), args.scenario)
        print(f"label {label}")
        if args.duration > 0:
            await run_soak(client, args, model, tokenizer, allocator, user_counts, label, tok_name)
        else:
            await run_levels(
                client, args, model, tokenizer, allocator, user_counts, label, tok_name
            )


def compare(paths):
    results = [json.loads(Path(p).read_text()) for p in paths]
    results = [r for r in results if r.get("levels")]
    user_counts = sorted({row["users"] for r in results for row in r["levels"]})
    columns = "total tok/s | tok/s per req | TTFT p50 | TTFT max | ITL p50 | ITL max gap |"
    print("| users |" + "".join(f" {r['label']}: {columns}" for r in results))
    print("|---|" + "---|" * 6 * len(results))
    for users in user_counts:
        cells = []
        for r in results:
            row = next((x for x in r["levels"] if x["users"] == users), None)
            if row is None:
                cells.append(" | | | | | |")
                continue
            s = row["summary"]
            cells.append(
                f" {fmt(s.get('total_tok_s'), 1)} | {fmt(s.get('tok_s_p50'), 1)} "
                f"| {fmt(s.get('ttft_p50'))} | {fmt(s.get('ttft_max'))} "
                f"| {fmt(s.get('itl_p50'))} | {fmt(s.get('itl_max'))} |"
            )
        print(f"| {users} |" + "".join(cells))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Closed-loop load test for an OpenAI-style server. "
        "ITL is measured between SSE chunks as the client sees them."
    )
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--model")
    parser.add_argument("--scenario", choices=SCENARIOS, default="distinct")
    parser.add_argument("--users", help="default 1,2,4,8 (5,8 for long-burst)")
    parser.add_argument("--requests-per-user", type=int, help="default 3 (1 for long-burst)")
    parser.add_argument("--max-tokens", type=int, help="default 128 (64 for long-burst)")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--questions", default="bench/questions.txt")
    parser.add_argument("--tokenizer", help="default: the model id from --model or /v1/models")
    parser.add_argument(
        "--long-tokens",
        type=int,
        default=2300,
        help="long-burst prompt size; the sum of the questions' token counts, so it is "
        "approximate to within one question; no chat template counted",
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--label", help="default: derived from /v1/stats and the scenario")
    parser.add_argument("--out", default="bench/results")
    parser.add_argument("--duration", type=float, default=0)
    parser.add_argument("--compare", nargs="+", metavar="RESULT")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    args.url = normalize_url(args.url)
    burst = args.scenario == "long-burst"
    if args.users is None:
        args.users = "5,8" if burst else "1,2,4,8"
    if args.requests_per_user is None:
        args.requests_per_user = 1 if burst else 3
    if args.max_tokens is None:
        args.max_tokens = 64 if burst else 128
    try:
        counts = [int(u) for u in args.users.split(",")]
    except ValueError:
        parser.error("--users must be comma separated integers")
    positive = [*counts, args.requests_per_user, args.max_tokens, args.runs, args.long_tokens]
    if min(positive) < 1:
        parser.error(
            "--users, --requests-per-user, --max-tokens, --runs and --long-tokens need >= 1"
        )
    return args


if __name__ == "__main__":
    args = parse_args()
    if args.self_test:
        self_test()
    elif args.compare:
        compare(args.compare)
    else:
        asyncio.run(main_async(args))
