# Sasta Ollama — Architecture

How a request moves through Sasta Ollama from HTTP ingress to Apple MLX token generation.

---

## 1. The Big Picture (Why Build a Mini-Ollama?)

When you run a model with Ollama or call a hosted API, everything happens inside a black box. **Sasta Ollama** opens that box on an Apple Silicon Mac:
1. It downloads an open-weight model from Hugging Face (like `Qwen2.5-3B-Instruct-4bit`) once to your SSD.
2. When you start the server (`make start`), it loads those ~1.75 GB weights **once** into Apple Silicon unified memory.
3. Every prompt travels through **6 small, readable layers** so you can inspect and test how real LLM serving optimizations work.

---

## 2. High-Level Architecture (HLD)

```mermaid
flowchart TD
    UI["Browser UI (React)<br/>Playground + 6 Live Tests<br/>http://127.0.0.1:8000"]
    API["1. FastAPI Entry<br/>POST /v1/chat/completions<br/>(backend/app/api/chat.py)"]
    VAL["2. Input Gatekeeper<br/>Pydantic checks roles, text & ranges<br/>Bad input → HTTP 422<br/>(backend/app/schemas/chat.py)"]
    Q{"3. Waiting Line<br/>1 GPU Worker + max 4 waiting<br/>(backend/app/services/scheduler.py)"}
    R429["Fail Fast → HTTP 429<br/>Retry-After: 2s<br/>(protects laptop RAM)"]
    CACHE["4. Prefix KV-Cache Shortcut<br/>Seen this System Prompt before?<br/>Clone saved KV tensors (max 512 MB, 5m TTL)<br/>(backend/app/services/cache.py)"]
    ENG["5. MLX Inference Engine<br/>Chunked Prefill (512 tok) → 1-token Decode Loop<br/>Custom Temp / Top-K / Top-P + Top-5 Probs + ITL<br/>(backend/app/services/engine.py)"]
    MET["6. Metrics & Live Stream<br/>Record TTFT, TPOT, p95 ITL, RAM<br/>Stream SSE chunks + watch for Stop/Cancel<br/>(backend/app/services/metrics.py)"]

    UI -->|"HTTP POST (JSON or SSE)"| API
    API --> VAL --> Q
    Q -->|"Queue full (5 active/waiting)"| R429
    Q -->|"Slot open"| CACHE --> ENG --> MET
    MET -->|"Live tokens + probabilities"| UI
```

---

## 3. Core Components

### 1. Model Loaded Once (`backend/app/main.py`)
- **Problem:** Reading 1.75 GB of weights from disk on every question would add a 2-second penalty every time.
- **Solution:** FastAPI's `lifespan` loads the model once on startup and stores it in `app.state` so every request reuses it instantly.

### 2. Dedicated GPU Thread + Bounded Queue (`backend/app/services/scheduler.py`)
- **Problem:** A laptop has 1 GPU. Running 8 requests at the same time on Metal causes memory spikes and crashes, and blocking FastAPI's main loop would freeze `/health` and the **Stop** button.
- **Solution:** Run GPU inference on **1 dedicated background thread** fed by a **4-slot waiting line** (max 5 concurrent jobs). If a 6th request arrives while busy, fail fast in ~20 ms with `HTTP 429` (`Retry-After: 2`).

### 3. Prefix KV-Cache (`backend/app/services/cache.py`)
- **Problem:** Before writing the first word, an LLM reads your entire prompt (**prefill**). Re-reading the same 1,000-word system prompt on every message wastes seconds.
- **Solution:** Save the attention memory (**KV-Cache**) of the system prompt in a thread-safe LRU cache (capped at `8` entries, `512 MB`, and `300s` TTL). On a repeat prompt, **clone** the saved snapshot so new decoding never corrupts it, and skip straight to reading the user's new message. Result: **22×–50× faster first token** with **zero change in output**.

### 4. Chunked Prefill & Custom Decode Loop (`backend/app/services/engine.py`)
- **Chunked Prefill:** Reads long prompts in `512`-token chunks so unified memory doesn't spike and cancellation can interrupt mid-prompt.
- **Explicit Decode Loop:** Generates **1 token at a time** in a Python `for step in range(max_tokens):` loop:
  1. Turns raw scores (**logits**) into probabilities (**softmax**).
  2. Applies **Temperature**, **Top-K**, and **Top-P** sampling and captures the **Top-5 candidate words** + exact step duration (**ITL**).
  3. Stops immediately on End-of-Sentence (**EOS**), `max_tokens` (skipping the redundant last forward pass), or client **Stop** (`cancel_event`).

### 5. Live Streaming & Cooperative Cancel (`backend/app/api/chat.py`)
- Tokens stream over **SSE** (`data: {...}\n\n` ending in `data: [DONE]\n\n`) so you see words immediately.
- Every 250 ms, FastAPI checks `request.is_disconnected()`. If the user clicks **Stop** or closes the tab, it flips `cancel_event`, halting the GPU thread on the very next token step.

---

## 4. Glossary

- **Prefill:** Reading the entire prompt at once before writing the first word.
- **Decode:** Generating the reply 1 word (token) at a time in a loop.
- **KV-Cache:** The model's working memory of tokens it already read.
- **TTFT:** *Time To First Token* — wait time before the first word appears.
- **ITL:** *Inter-Token Latency* — milliseconds between consecutive words during streaming.
- **TPOT:** *Time Per Output Token* — average decode milliseconds per word.
- **SSE:** *Server-Sent Events* — streaming words one-by-one over HTTP as they are created.

---

## 5. Frontend UI (`frontend/`)

FastAPI serves the compiled React + TypeScript bundle (`frontend/dist/`) directly at `http://127.0.0.1:8000` (single process, zero CORS setup needed):
- **Playground (`PlaygroundView.tsx`):** Single-run prompt box with inline sampling knobs, hoverable `i` explanations with examples (`InfoTip.tsx`), live readable output, clickable numbered tokens on the left, and a scrollable step-by-step trace (`ITL ms` + Top-5 probabilities) on the right.
- **Tests (`TestSuiteView.tsx`):** 6 live, tunable tests you can run with one click (`Run All 6 Tests`) to verify Prefix KV-Cache exact match, per-token ITL jitter, sampling math, multi-turn cache isolation, `max_tokens`/EOS bounds, and `429`/cancel/`422` resilience.

Measured Apple M2 results are in **[docs/BENCHMARKS.md](BENCHMARKS.md)**.
