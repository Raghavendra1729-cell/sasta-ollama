import argparse
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

import httpx
from loadtest import auth_headers, model_id_from, normalize_url

PARAGRAPH = (
    "You are a support assistant for a small public library. The library lends books, "
    "magazines and tablets, runs a reading hour for children on Saturday mornings, and "
    "offers quiet desks that can be booked by the hour. Members may keep a book for three "
    "weeks and renew it once if nobody is waiting for it. Late returns cost two rupees a "
    "day, up to a limit equal to the price of the book. Answer politely and briefly, and "
    "say so plainly when you do not know something. "
)
REPEATS = 8
QUESTION = "How long can I keep a book?"


def stream_once(client, url, model):
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": PARAGRAPH * REPEATS},
            {"role": "user", "content": QUESTION},
        ],
        "stream": True,
        "temperature": 0,
        "max_tokens": 32,
        "stream_options": {"include_usage": True},
    }
    start = time.perf_counter()
    ttft = None
    text = ""
    prompt_tokens = None
    with client.stream("POST", f"{url}/chat/completions", json=body) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            chunk = json.loads(line[5:])
            if chunk.get("error"):
                raise SystemExit(f"the stream failed: {chunk['error'].get('message')}")
            if chunk.get("usage"):
                prompt_tokens = chunk["usage"]["prompt_tokens"]
            for choice in chunk.get("choices") or []:
                piece = choice.get("delta", {}).get("content")
                if piece:
                    if ttft is None:
                        ttft = (time.perf_counter() - start) * 1000
                    text += piece
    if ttft is None:
        raise SystemExit("the stream ended without any text")
    return ttft, text, prompt_tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model")
    parser.add_argument("--out", default="bench/results")
    args = parser.parse_args()
    args.url = normalize_url(args.url)
    timeout = httpx.Timeout(None, connect=10)
    with httpx.Client(timeout=timeout, headers=auth_headers()) as client:
        model = args.model or model_id_from(client.get(f"{args.url}/models"), args.url)
        cleared = client.post(f"{args.url}/cache/clear")
        if cleared.status_code != 200:
            print(f"cache/clear returned {cleared.status_code}; the first request may not be cold")
        cold_ttft, cold_text, prompt_tokens = stream_once(client, args.url, model)
        warm = [stream_once(client, args.url, model) for _ in range(4)]
    warm_ttfts = [w[0] for w in warm]
    warm_median = statistics.median(warm_ttfts)
    print(f"prompt_tokens: {prompt_tokens}")
    print(f"cold TTFT: {cold_ttft:.0f} ms")
    print(f"warm TTFT median: {warm_median:.0f} ms (n={len(warm_ttfts)})")
    print(f"cold / warm: {cold_ttft / warm_median:.1f}x")
    identical = all(w[1] == cold_text for w in warm)
    print(f"answers identical: {identical}")
    result = {
        "label": "prefix-check",
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "url": args.url,
        "model": model,
        "prompt_tokens": prompt_tokens,
        "cold_ttft_ms": round(cold_ttft, 1),
        "warm_ttft_ms": [round(t, 1) for t in warm_ttfts],
        "warm_ttft_median_ms": round(warm_median, 1),
        "answers_identical": identical,
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"prefix-check-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(result, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
