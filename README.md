# Sasta Ollama

A local LLM inference server for Apple Silicon Macs built with **Apple MLX** and **FastAPI**.

## Why I Built This

I wanted a small local clone of Ollama where I could pull open-weight models from Hugging Face (like `Qwen2.5-3B-Instruct-4bit`) and control the serving stack myself instead of wrapping Ollama or `mlx_lm.generate()`.

What I built directly on `mlx.core` and model forward passes:
- **Chunked prefill & explicit decode loop:** `512`-token chunked prefill and a manual token-by-token loop with Temperature, Top-K, Top-P sampling, unfiltered Top-5 token probabilities, and per-token latency (`ITL`).
- **Prefix KV-Cache:** Thread-safe LRU + TTL cache that clones saved system-prompt KV tensors so repeat prompts skip re-reading them (**22.6×–50.6×** faster TTFT in `make bench` on 467–1,317-token prompts; **13.5×** in the live UI test on ~450 tokens, with bit-identical `T=0` outputs).
- **Backpressure & cancellation:** Single dedicated GPU worker thread with a bounded FIFO queue (`HTTP 429` + `Retry-After: 2` on bursts) and cooperative GPU cancellation on client disconnect.
- **Inspection UI & live test suite:** A minimal React debugger showing every generated token, its Top-5 candidate probabilities, and 6 tunable live GPU tests.

---

## Quick Start

Requires an **Apple Silicon Mac** (M1 / M2 / M3 / M4), Python 3.10+, and Node.js 18+.

```bash
make setup    # creates .env, installs Python + Node deps, builds the UI
make start    # runs backend API + built UI together on http://127.0.0.1:8000
```

Open **http://127.0.0.1:8000**.

Other commands:
- `make dev` — runs backend (`:8000`) and Vite frontend hot-reload (`:5173`) together (`Ctrl+C` stops both).
- `make test` — runs the backend unit & API suite (`19/19`, ~0.25s, no GPU weights needed).
- `make bench` — runs the 7-part live GPU benchmark (`scripts/benchmark.py`).

> First startup downloads `mlx-community/Qwen2.5-3B-Instruct-4bit` (~1.75 GB) once to `~/.cache/huggingface`. Subsequent restarts load from SSD in **~2 seconds**. Change `MODEL_ID` in `.env` to run any compatible MLX chat/instruct decoder model (e.g., Qwen2.5, Llama 3).

---

## Walkthrough

### 1. Playground — Token & Step Probability Debugger
![Playground — Token and Decode Step Probability Debugger](docs/assets/playground.png)

- **Prompt & Sampling Controls (top-left):** Enter a prompt and tune `Temperature`, `Top-K`, `Top-P`, `Max tokens`, and `Prefix cache`.
- **Output & Tokens (middle-left):** Streams output over SSE and indexes every generated token (`0`, `1`, `2`, …). Clicking any token (here **`12 ·system`**) highlights that decode step on the right.
- **Steps (right):** Lists every decode step with the chosen token, step duration (`30.7 ms`), and the **Top-5 candidates** considered (`·system 32.7%`, `·type 26.2%`, `·data 20.5%`, …).
- **Stats Bar (bottom):** Reports `TTFT`, `TPOT`, `p95 ITL`, `Decode` throughput (`tok/s`), `Cache` (`HIT`/`MISS`), `Peak GPU` memory, and `Finish` reason (`Stop` vs `Max tokens`).

### 2. Playground — Prefix Cache HIT & Sampling in Action
![Playground — Prefix Cache HIT and Hover Tooltip](docs/assets/playground-cache-hit.png)

- **Prefix Cache Reuse (`Cache HIT (19)`):** Reusing the same system prompt clones the cached KV tensors instead of recomputing them.
- **Stochastic Sampling (`Step 6`):** At `Temperature = 0.7`, the sampler picks **`·memory` (37.5%)** over rank #1 `·precision` (57.3%).

### 3. Tests 1 & 2 — Prefix Cache Speedup & Per-Token ITL Jitter
![Tests 1 & 2 — Prefix KV-Cache Speedup and Per-Token ITL Jitter](docs/assets/tests-speed.png)

- **Test 1 — Prefix KV-Cache:** Runs a ~450-token system prompt cold (`1,627 ms`) and warm (`120 ms`, **`13.5×` faster**), checks bit-identical **Exact match** at `T=0`, and runs a follow-up query to confirm cached tensors are **Clone safe**.
- **Test 2 — Decode Latency & ITL Jitter:** Generates 48 tokens and plots each step's `ITL` against the `65 ms` SLO (`p50 27.7 ms`, `p95 30.6 ms`, `36.4 tok/s`).

### 4. Tests 3 & 4 — Sampling Math & Multi-Turn Cache Isolation
![Tests 3 & 4 — Sampling Math and Multi-Turn Context Isolation](docs/assets/tests-sampling.png)

- **Test 3 — Sampling Math:** Verifies `T=0.0` is deterministic (`Exact match`, `24/24` rank-#1 picks) while `T=1.2` flattens Step-0 Top-1 probability (`63.5% → 54.7%`) and samples alternatives (`16/24` non-#1 picks).
- **Test 4 — Multi-Turn Context:** Stores `BLUE-42` in Turn 1 (`1,583 ms` MISS) and recalls it in Turn 2 (`229 ms` **Cache HIT**), proving prefix reuse stays isolated from conversation history.

### 5. Tests 5 & 6 — Decode Loop Bounds & Resilience
![Tests 5 & 6 — Decode Loop Bounds and Resilience (429, Cancel, 422)](docs/assets/tests-resilience.png)

- **Test 5 — Decode Loop Bounds:** Confirms the loop stops cleanly at `max_tokens` (`finish: length · 12/12 tok`) and on natural EOS (`finish: stop · 1/64 tok`).
- **Test 6 — Resilience (`429`, Cancel, `422`):**
  - **Burst (`8` concurrent requests, queue cap `4`):** `5× 200 OK`, `3× 429` in `12–56 ms` with `Retry-After: 2`, `0× 5xx`.
  - **Cancel:** Aborts a 200-token stream at token `8` and verifies the server's `cancelled` counter increments immediately.
  - **422 Guard:** Rejects blank prompts, invalid roles, and `temperature > 2` in `< 10 ms` before reaching the GPU queue.

---

## Request Flow

```text
Prompt
  │
  ▼
1. Pydantic Validation   (reject blank prompts or out-of-range params → HTTP 422)
  │
  ▼
2. Bounded GPU Queue     (1 GPU worker + max 4 waiting; overflow → HTTP 429)
  │
  ▼
3. Prefix KV-Cache       (system prompt match? clone saved KV tensors → skip prefill)
  │
  ▼
4. Prefill & Decode      (512-tok chunked prefill → 1-token decode loop + Top-5 probs)
  │
  ▼
5. SSE Stream            (stream tokens + ITL ms; cancel GPU immediately on disconnect)
```

Full architecture diagram and component details: **[docs/DESIGN.md](docs/DESIGN.md)**.

---

## Benchmarks

Measured via `make bench` on an **Apple M2 (16 GB Unified Memory)** with `Qwen2.5-3B-Instruct-4bit`:

- **Prefix KV-Cache:** `1,804.0 ms → 79.9 ms` (**22.6× faster**, 467-tok prompt / 451 cached system tokens) and `4,273.5 ms → 84.4 ms` (**50.6× faster**, 1,317-tok prompt / 1,301 cached system tokens), `Exact Match: PASS`.
- **Decode Throughput & Latency (`n=5`):** **`34.1 tok/s`** mean, **`TPOT 29.8 ms`** mean, **`p95 ITL 40.1 ms`** worst run, **`1.93 GB`** peak GPU.
- **Burst Backpressure (`8` concurrent, queue cap `4`):** **`5× 200 OK`**, **`3× 429`** in `~22 ms`, **`0× 5xx`**.
- **Unit & API Suite (`make test`):** **`19/19` passing in `0.25s`**.

Full report, methodology, and raw CLI output: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

---

## Settings & Metrics Reference

| Term | What It Controls / Measures | Example |
| --- | --- | --- |
| **Temperature** | Scales logits before softmax; lower is safer, higher explores alternatives. | `0.0` always picks argmax; `0.7` is balanced; `1.2` flattens probabilities. |
| **Top-K** | Restricts sampling to the `K` highest-probability tokens. | `Top-K = 40` masks out rank 41+. |
| **Top-P** | Keeps the smallest top token set whose cumulative probability reaches `P`. | `Top-P = 0.9` keeps the top 90% probability mass. |
| **Prefix Cache** | Reuses cloned KV tensors for repeated system prompts. | Skips recomputing unchanged system tokens on repeat turns. |
| **TTFT** | *Time To First Token* — prefill + first decode latency. | Dominated by prompt length unless Prefix Cache hits. |
| **TPOT** | *Time Per Output Token* — mean decode ms per generated token. | `30 ms` ≈ `33 tok/s`. |
| **p95 ITL** | *95th-percentile Inter-Token Latency* — tail spacing between consecutive tokens. | Catches streaming stutters that mean throughput hides. |

---

## Direct API (`curl`)

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "system", "content": "Answer concisely."},
      {"role": "user", "content": "Why is LLM decode memory-bandwidth bound?"}
    ],
    "max_tokens": 128,
    "temperature": 0.2,
    "stream": false
  }'
```

---

## Project Layout

```text
Sasta Ollama/
├── .env.example                 # Model ID, port, queue cap, and cache limits
├── Makefile                     # setup, start, dev, test, bench
├── LICENSE                      # MIT
├── backend/
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py              # FastAPI lifespan, CORS, routes, static UI mount
│   │   ├── config.py            # Startup-validated settings from .env
│   │   ├── api/                 # chat.py (/v1/chat/completions) & system.py (/health, /metrics, /v1/models, /cache/clear)
│   │   ├── schemas/             # chat.py (Pydantic input validation)
│   │   └── services/            # engine.py, cache.py, scheduler.py, metrics.py
│   └── tests/
│       └── test_backend.py      # 19 unit & API tests
├── frontend/                    # React + Vite + TypeScript (Playground + 6 Live Tests)
├── docs/
│   ├── DESIGN.md                # Architecture & request flow
│   ├── BENCHMARKS.md            # M2 benchmark report & raw CLI output
│   └── assets/                  # UI screenshots
└── scripts/
    └── benchmark.py             # 7-part live benchmark script
```

---

## Tradeoffs

- **Apple MLX vs PyTorch MPS / llama.cpp:** MLX maps directly to Apple Silicon unified memory and 4-bit weights while keeping chunked prefill, KV-cache cloning, and the decode loop readable in Python. On NVIDIA GPUs in production, I would replace `engine.py` and the single-worker `scheduler.py` with **vLLM** or **SGLang** behind the same FastAPI response schema (mapping OpenAI `logprobs` to the step trace) without changing the React UI.
- **4-bit 3B (`Qwen2.5-3B-Instruct-4bit`):** Autoregressive decode is memory-bandwidth bound (~100 GB/s on M2). 4-bit quantization cuts model size from ~6 GB (FP16) to ~1.75 GB, roughly tripling decode speed while keeping memory headroom on a 16 GB machine.
- **Scaling Beyond One Laptop:** Replace the single-worker FIFO queue with **continuous batching + PagedAttention**, deploy multiple GPU replicas behind a prefix-aware router, and share prefix KV blocks across nodes.
