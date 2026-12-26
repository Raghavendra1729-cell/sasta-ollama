"""How long does one user's stream freeze when a second user joins? One request writes; once it
is under way a second one joins, first with a short question, then with a long prompt."""

import argparse
import asyncio
import json
import statistics
from datetime import datetime
from itertools import pairwise
from pathlib import Path

import httpx
from loadtest import (
    auth_headers,
    build_long_prompt,
    first_model_id,
    load_questions,
    load_tokenizer,
    machine_info,
    normalize_url,
    question_lengths,
    send_request,
)

WRITER_PROMPT = "Write a long story about a lighthouse keeper who finds a map."
WRITER_TOKENS = 300
JOIN_AFTER_S = 2.0
JOINER_TOKENS = 16


async def measure_join(ask, joiner_prompt):
    """Longest gap between two chunks of the writer's stream around the join, its usual gap,
    and the joiner's time to first token."""
    writer = asyncio.create_task(ask(WRITER_PROMPT, WRITER_TOKENS))
    await asyncio.sleep(JOIN_AFTER_S)
    joiner = await ask(joiner_prompt, JOINER_TOKENS)
    written = await writer
    for record in (written, joiner):
        if record["error"] or record["status"] != 200:
            raise SystemExit(f"a request failed: {record['error'] or record['status']}")
    gaps = [b - a for a, b in pairwise(written["chunk_ms"])]
    if written["chunk_ms"][-1] < JOIN_AFTER_S * 1000 + joiner["ttft_ms"]:
        raise SystemExit("the first request ended before the second one joined")
    return {
        "longest_pause_ms": round(max(gaps), 1),
        "usual_gap_ms": round(statistics.median(gaps), 1),
        "joiner_ttft_ms": round(joiner["ttft_ms"], 1),
    }


async def run(args):
    questions = load_questions(args.questions)
    url = normalize_url(args.url)
    timeout = httpx.Timeout(None, connect=10)
    async with httpx.AsyncClient(timeout=timeout, headers=auth_headers()) as client:
        model = await first_model_id(client, url)
        tokenizer = load_tokenizer(model)
        lengths = question_lengths(tokenizer, questions)

        async def ask(prompt, max_tokens):
            messages = [{"role": "user", "content": prompt}]
            return await send_request(client, url, model, messages, max_tokens, 0, tokenizer)

        await ask(WRITER_PROMPT, 8)
        joiners = {
            "short": lambda i: questions[i],
            "long": lambda i: build_long_prompt(questions, lengths, i, args.long_tokens),
        }
        results = {}
        for name, prompt_for in joiners.items():
            runs = [await measure_join(ask, prompt_for(i)) for i in range(args.runs)]
            median = {key: statistics.median(r[key] for r in runs) for key in runs[0]}
            results[name] = {"median": median, "runs": runs}
            print(f"{name:5}", "  ".join(f"{key} {value:.0f}" for key, value in median.items()))
    return {
        "label": args.label,
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "url": url,
        "model": model,
        "long_tokens": args.long_tokens,
        "machine": machine_info(),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--questions", default="bench/questions.txt")
    parser.add_argument("--long-tokens", type=int, default=1200)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--label", default="join-pause")
    parser.add_argument("--out", default="bench/results")
    args = parser.parse_args()
    result = asyncio.run(run(args))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = Path(args.out) / f"{args.label}-{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
