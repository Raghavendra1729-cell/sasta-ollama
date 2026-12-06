# Sasta Ollama — Measured Benchmarks

All numbers below were measured locally on an **Apple M2 MacBook (8-core GPU, 16 GB Unified Memory)** running **`mlx-community/Qwen2.5-3B-Instruct-4bit`** (~1.75 GB on disk) served directly by FastAPI + Apple MLX (`http://127.0.0.1:8000`).

---

## Summary Table

| Benchmark | Measured Result | What It Proves |
| --- | --- | --- |
| Model cold load (local SSD → GPU) | **1.78 s** | Loaded once at startup via FastAPI `lifespan` |
| Prefix cache — 467-tok prompt (Cold → Warm TTFT) | **1,804.0 ms → 79.9 ms** (**22.58× faster**) | Reusing system prompt KV tensors skips 451 tokens |
| Prefix cache — 1,317-tok prompt (Cold → Warm TTFT) | **4,273.5 ms → 84.4 ms** (**50.63× faster**) | Reusing long system prompt skips 1,301 tokens |
| Prefix cache correctness (`T=0.0`) | **Exact Match: PASS** · **Clone Safe: PASS** | 0 numerical drift between cold & warm; follow-up decode doesn't corrupt cached tensors |
| Warm TTFT (`p50` / `p95`, `n=5`) | **125.7 ms / 131.1 ms** | Consistently fast first token when prefix is cached |
| Decode latency (mean `TPOT` / max `p95 ITL`, `n=5`) | **29.8 ms / 40.1 ms** | Smooth token-by-token typing with no micro-stalls |
| Decode throughput & peak GPU memory | **34.1 tok/s** · **1.93 GB** | Memory-bandwidth-efficient 4-bit execution on 16 GB unified memory |
| Prefix KV-Cache footprint (2 cached prefixes) | **72.0 MB** / 512.0 MB cap | Bounded LRU + 300s TTL prevents unbounded RAM growth |
| Sampling math (`T=0.0` vs `T=1.2`) | **PASS** (Step-0 Top-1: **52.8% → 44.6%**, `7/24` non-#1 picks) | `T=0` is 100% deterministic; higher temp flattens softmax and samples alternatives |
| Multi-turn recall + prefix cache HIT | **PASS** (TTFT **218.9 ms**, exact code recalled) | Cached system prompt stays isolated from prior conversation turns |
| Decode loop bounds (`max_tokens=12` / EOS) | **PASS** (`12/12` `length`, `1/64` `stop`) | Custom `for` loop stops cleanly at exact cap or natural EOS |
| SSE first-chunk latency & mid-stream cancel | **PASS** (first chunk **219.2 ms**, aborted at 8 tok, `cancelled` `+1`) | Disconnecting frees the GPU immediately instead of finishing 200 tokens |
| 8× concurrent burst (`MAX_QUEUE_SIZE=4`) | **5× `200 OK`**, **3× `429`** (**22.0–22.3 ms**), **0× `5xx`** | Overflow fails fast with `Retry-After: 2` instead of crashing or hanging |
| Pydantic input guard (3 malformed payloads) | **PASS** (`3/3` `HTTP 422`) | Bad inputs are blocked in milliseconds before touching the GPU queue |

---

## Why These Metrics Matter

- **TTFT (Time To First Token):** How long you wait before the first word appears. Dominated by **prefill** (reading the prompt). Our Prefix KV-Cache cuts a 1,317-token prompt from **4.27 seconds down to 84 ms (50.6× faster)** by cloning saved KV tensors for repeated system prompts.
- **TPOT (Time Per Output Token) & p95 ITL (Inter-Token Latency):** Average `tok/s` can hide stutters. Measuring every individual decode step's `itl_ms` proves steady ~30 ms token generation (`p95 ITL = 40.1 ms`) with zero memory-thrashing pauses.
- **Zero-Drift Cache Equivalence:** Speed is meaningless if caching changes answers. At `temperature=0.0`, both the 467-token and 1,317-token cached responses match uncached prefill **byte-for-byte**, and a subsequent different user prompt still gets a clean cache HIT (proving our cloned KV layers never mutate cached snapshots).
- **Fast-Fail Backpressure (`HTTP 429`):** With 1 Metal GPU worker and `MAX_QUEUE_SIZE=4` (capacity 5), firing 8 simultaneous requests serves 5 cleanly (`200 OK`) and rejects the extra 3 in **~22 ms** with `HTTP 429` + `Retry-After: 2` and **zero `5xx` errors**.

---

## How to Reproduce These Benchmarks

1. Start the server in Terminal 1:
   ```bash
   make start
   ```
2. Run the full 7-part benchmark suite in Terminal 2:
   ```bash
   make bench
   # equivalent: .venv/bin/python scripts/benchmark.py
   ```
3. Run the fast backend unit & API test suite (19 tests, ~0.25s, no GPU weights needed):
   ```bash
   make test
   ```
4. Or run all 6 interactive visual benchmarks live in your browser at **http://127.0.0.1:8000/?view=tests** (where you can tweak prompt length, concurrency, SLO, temperature, and token caps on the spot).

---

## Raw CLI Output (`make bench`)

```text
Target: http://127.0.0.1:8000 | Service: Sasta Ollama | Model: mlx-community/Qwen2.5-3B-Instruct-4bit | Load: 1.78s

[1] Prefix Cache (~470 tok): Cold=1804.0 ms (467 tok) -> Warm=79.9 ms (451 skipped) | 22.58x faster | ExactMatch=PASS | CloneSafe=PASS
[1] Prefix Cache (~1.3k tok): Cold=4273.5 ms (1317 tok) -> Warm=84.4 ms (1301 skipped) | 50.63x faster | ExactMatch=PASS | CloneSafe=PASS
[2] Warm Latency (n=5): p50 TTFT=125.7 ms | p95 TTFT=131.1 ms | TPOT=29.8 ms | p95 ITL=40.1 ms | Decode=34.1 tok/s | Peak GPU=1.93 GB
[3] Sampling Math:     Greedy=PASS | Step-0 Top-1 52.8% -> 44.6% | Non-#1 picks=7/24
[4] Multi-Turn Cache:  PASS (CacheHIT=True, Recalled=True, TTFT=218.9 ms)
[5] Loop Bounds:       PASS (cap=12/12 length, eos=1/64 stop)
[6] SSE & Cancel:      PASS (first SSE chunk=219.2 ms, aborted @ 8 tok, cancelled 3 -> 4)
[7] Burst & 422 Guard: 200=5, 429=3 (Retry-After=2, 429 latency=[22.0, 22.2, 22.3] ms), 5xx=0, 422 Guard=PASS
```
