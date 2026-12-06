# Sasta Ollama — Architecture

How a request moves through Sasta Ollama from HTTP ingress to Apple MLX token generation.

---

## 1. Overview

Sasta Ollama runs an open-weight chat model (`mlx-community/Qwen2.5-3B-Instruct-4bit`, ~1.75 GB on disk) locally on Apple Silicon unified memory. FastAPI loads the weights once at startup and routes every chat request through six small, inspectable components: input validation, bounded GPU scheduling, prefix KV caching, chunked prefill + explicit decode, SSE streaming with cancellation, and latency/memory telemetry.

---

## 2. High-Level Architecture

```mermaid
flowchart TD
    UI["Browser UI (React)<br/>Playground + 6 Live Tests<br/>http://127.0.0.1:8000"]
    API["1. FastAPI Entry<br/>POST /v1/chat/completions<br/>(backend/app/api/chat.py)"]
    VAL["2. Request Validation<br/>Pydantic checks roles, text & bounds<br/>Bad input → HTTP 422<br/>(backend/app/schemas/chat.py)"]
    Q{"3. Bounded FIFO Queue<br/>1 GPU Worker + max 4 waiting<br/>(backend/app/services/scheduler.py)"}
    R429["Fail Fast → HTTP 429<br/>Retry-After: 2s<br/>(protects unified memory)"]
    CACHE["4. Prefix KV-Cache<br/>System prompt prefix hit?<br/>Clone saved KV tensors (max 512 MB, 5m TTL)<br/>(backend/app/services/cache.py)"]
    ENG["5. MLX Inference Engine<br/>Chunked Prefill (512 tok) → 1-token Decode Loop<br/>Temp / Top-K / Top-P + Top-5 Probs + ITL<br/>(backend/app/services/engine.py)"]
    MET["6. Metrics & SSE Stream<br/>Record TTFT, TPOT, p95 ITL, RAM<br/>Stream chunks + cooperative cancel<br/>(backend/app/services/metrics.py)"]

    UI -->|"HTTP POST (JSON or SSE)"| API
    API --> VAL --> Q
    Q -->|"Queue full (5 active/waiting)"| R429
    Q -->|"Slot open"| CACHE --> ENG --> MET
    MET -->|"Tokens + probabilities"| UI
```

---

## 3. Core Components

### 1. Startup Lifecycle (`backend/app/main.py`)
- FastAPI's `lifespan` context manager loads model weights once into Apple Silicon unified memory (~1.78 s from local SSD) and attaches `engine`, `scheduler`, and `metrics` to `app.state` so all routes share a single in-memory instance.

### 2. Dedicated GPU Thread & Bounded Queue (`backend/app/services/scheduler.py`)
- Running multiple Metal forward passes concurrently on a single laptop GPU spikes unified memory, and running inference on FastAPI's `asyncio` loop would block `/health` and disconnect handling.
- Inference runs on **1 dedicated background thread** fed by a **4-slot FIFO queue** (5 active/waiting jobs max). Overflow fails fast in ~20 ms with `HTTP 429` (`Retry-After: 2`).

### 3. Prefix KV-Cache (`backend/app/services/cache.py`)
- Re-running prefill on the same long system prompt wastes seconds on every request.
- Attention KV tensors for the system prompt prefix are stored in a thread-safe LRU cache (`8` entries max, `512 MB` budget, `300s` TTL). On a cache hit, the saved KV layers are **cloned** before decoding so new tokens never mutate the cached snapshot. On Apple M2, this cuts TTFT by **22.6×–50.6×** in `make bench` (467–1,317-token prompts) and **13.5×** in the live UI test (~450 tokens), with bit-identical `T=0` outputs.

### 4. Chunked Prefill & Custom Decode Loop (`backend/app/services/engine.py`)
- **Chunked Prefill:** Processes long prompts in `512`-token chunks to cap peak unified-memory allocation and allow cancellation between chunks.
- **Explicit Decode Loop:** Generates **1 token per iteration** in `for step in range(max_tokens):`:
  1. Casts logits to `float32`, applies temperature scaling (`T=1.0` for inspection when `T <= 0`), runs `softmax`, and captures the unfiltered **Top-5 candidate probabilities**.
  2. Returns `mx.argmax` if `T <= 0`; otherwise applies **Top-K** masking and **Top-P** nucleus filtering, renormalizes, and samples via `mx.random.categorical`.
  3. Measures per-token **ITL** across loop iterations in `stream_generate`, skips the redundant final forward pass on `step == max_tokens - 1`, and halts immediately on EOS, `max_tokens`, or `cancel_event`.

### 5. Live Streaming & Cooperative Cancellation (`backend/app/api/chat.py`)
- Tokens stream over **SSE** (`data: {...}\n\n`, terminating with `data: [DONE]\n\n`).
- During active streaming, client disconnects trigger ASGI task cancellation (`asyncio.CancelledError` → `finally` sets `cancel_event`). During queue wait or prefill idle windows, `asyncio.wait_for(..., timeout=0.25)` polls `request.is_disconnected()` every 250 ms. The GPU thread checks `cancel_event` between 512-token prefill chunks and before every decode step.

---

## 4. Frontend UI (`frontend/`)

FastAPI serves the compiled React + TypeScript bundle (`frontend/dist/`) on `http://127.0.0.1:8000` (single origin in `make start`; Vite proxies `/v1` on `:5173` in `make dev`, with `CORS_ORIGINS` configurable in `.env`):
- **Playground (`PlaygroundView.tsx`):** Prompt + system prompt controls, inline sampling knobs, live output, clickable token index on the left, and a scrollable step-by-step trace (`ITL ms` + Top-5 probabilities) on the right.
- **Tests (`TestSuiteView.tsx`):** 6 tunable live GPU tests covering Prefix KV-Cache speedup & exact match, per-token ITL jitter, sampling math, multi-turn cache isolation, `max_tokens`/EOS bounds, and `429`/cancel/`422` resilience.

Measured Apple M2 results are in **[docs/BENCHMARKS.md](BENCHMARKS.md)**.
