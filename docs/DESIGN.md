# Design

## What it is

A FastAPI server that runs `mlx-community/Qwen2.5-3B-Instruct-4bit` on the Mac's GPU through MLX, with my own prefill and decode loop, my own batch KV cache, a prefix cache for repeated system prompts, and an OpenAI-compatible API. A React + TypeScript UI is served from the same port. The reasons behind each choice are in DECISIONS.md.

## High level

```mermaid
flowchart LR
    C[OpenAI client / gateway / UI] -->|POST /v1/chat/completions| R[routes<br/>api/chat.py]
    R -->|size checks, unsupported fields, queue room<br/>schemas, api/validation.py| S[request building<br/>services/completions.py]
    S -->|tokenize in a worker thread| G[GenRequest]
    G -->|submit, or 429| Q[(waiting queue<br/>bounded)]
    subgraph GPU thread
      L[scheduler loop<br/>services/scheduler.py] --> P[prefill a group or one chunk<br/>engine.py]
      L --> D[one decode step for all rows<br/>engine.decode_step + sampler.py]
      P -->|prompt done| B[Batch<br/>services/batch.py]
      D --- B
      P <--> X[(prefix cache<br/>services/prefix_cache.py)]
    end
    Q --> L
    L -->|token, done, error events| E[per-request asyncio queue]
    E --> R
    R -->|JSON or SSE| C
    H[GET /health, /v1/stats, /metrics] -. short lock .-> L
```

Layers (paths are under `backend/app/`):

- `api/` holds everything HTTP: routes, checks that answer with a status code (`validation.py`), SSE framing, client disconnect, the body size limit and the shared-secret dependency.
- `services/` holds the logic and never sees HTTP: `completions.py` (building a `GenRequest`, OpenAI response shapes as plain dicts), `scheduler.py` (the loop), `engine.py` (model calls and prefill state), `batch.py` (batch KV cache), `sampler.py`, `stops.py` (detokenizing and stop strings), `metrics.py` (counters and per-request timing), `prefix_cache.py`, `model_host.py` (background model load), `prometheus.py`.
- `schemas/chat.py` holds the Pydantic request model and the list of OpenAI fields that are refused, `errors.py` the OpenAI error shape, `config.py` every setting and the sampling defaults.

## One request

1. The route validates the body. Fields that would change the answer and are not implemented get 400 (`unsupported_parameter`); the model name, `n`, message count and size are checked, and a full queue is refused with 429 before any tokenizing.
2. The prompt is rendered with the chat template and tokenized in a worker thread. If it starts with a system message, its tokens become the prefix-cache key.
3. `scheduler.submit` checks the context limit (400 if the prompt does not fit, `max_tokens` lowered if only the answer does not fit) and the queue, then wakes the GPU thread.
4. The GPU thread admits it with whatever else is waiting and fits, prefills it (from a prefix-cache clone on a hit), adds it to the batch, and from then on produces one token for it per decode step.
5. Every token goes back as an event through `loop.call_soon_threadsafe` into the request's asyncio queue. The route turns events into OpenAI chunks or one JSON body.
6. If the client goes away, the route sets the request's cancel flag; the loop drops the row at its next step.

## The loop

One thread owns the model and the batch. Each turn:

1. Drop cancelled requests from the waiting queue.
2. Admit, if nothing is being prefilled and a slot is free: take waiting requests in order while they fit the free slots and the prefill budget (rows times the longest prompt; 512 positions, or 128 while other rows are writing) and share the same prefix-cache situation. At least one is always taken.
3. If something is being prefilled, read and send the decode step that is in flight first.
4. Prefill: a group runs as one right-padded forward pass; a single prompt over the budget runs one chunk. Prefill covers every prompt token except the last, and only the cache is evaluated, so the output head never runs. A finished prompt's cache is added to the batch as a new row, with its last prompt token as the row's next input.
5. Decode, one step ahead: start step n+1 on the GPU from step n's tokens (still an `mx.array`, plus the last prompt token of any row that just joined), then read step n's tokens with one `.tolist()` and, for each row, detokenize, check stop strings, EOS, `max_tokens` and cancel, and send the event. Rows that finished leave the batch and the in-flight step.
6. Sleep on a condition variable only when there is nothing to do.

A step is one forward pass of shape `(rows, 1)` and one sampling graph for all rows (`sampler.sample_batch`: greedy, temperature, top-k, top-p, and top-5 only when a row asked for `debug`). MLX's pool of freed arrays is capped at 1 GB when the engine loads.

## The batch KV cache

The model's attention code (mlx-lm's Qwen2) touches its cache through three things: `offset` (fed to RoPE), `update_and_fetch(keys, values)`, and `make_mask(N)` on the first layer. `BatchLayerCache` provides exactly those for one layer:

- `keys`, `values`: `(rows, 2 heads, columns, 128)`, float16 on the real model. All rows share the column count; shorter rows are padded on the left.
- `left_pad[row]`: padding columns in front of the row. A row's real length is `length - left_pad[row]`.
- `offset`: an array of real lengths, one per row. `mx.fast.rope` accepts an array offset, so each row's new token gets the position it would have alone.
- `make_mask(1)`: `(rows, 1, 1, columns + 1)` booleans, false on each row's padding. It is one column wider because the new token's column is appended before attention. Only decode uses it; prefill runs on a plain mlx-lm cache.

Example with three rows of real lengths 3, 7 and 5 (`.` is padding, `x` a real token):

    row 0   . . . . x x x     left_pad 4, offset 3
    row 1   x x x x x x x     left_pad 0, offset 7
    row 2   . . x x x x x     left_pad 2, offset 5

Adding a row: if it is shorter than the batch, pad it on the left; if longer, pad every existing row on the left by the difference. Removing rows: drop them, then cut off any padding columns that every remaining row now has. `Batch` does this across all 36 layers, building the new arrays first and assigning them only when every layer is done. The new arrays stay lazy and are computed with the next decode step.

## Group prefill

Requests prefilled together are right-padded to the longest and run on one mlx-lm `KVCache` with batch size K (on a prefix hit, the cached prefix is repeated K times first). The causal mask means a real token never sees the padding after it. Afterwards each row's real columns are cut out into a single-row cache, which `Batch.add_row` left-pads into the running batch like any other join.

## Prefix cache

A thread-safe LRU of system-prompt KV caches (8 entries, 512 MB, 5 minute TTL). A request whose system prompt is cached starts from a clone and prefills only the rest. On a miss, prefill stops once at the end of the system prompt and saves the cache there. Per-row positions are what make a cached entry usable by any row.

## Failure handling

- Bad input: 400 (or 404 for an unknown model, 413 for a big body) before anything reaches the GPU thread.
- Full queue: 429 with `Retry-After: 2`.
- Model not loaded yet: 503 with `Retry-After: 5`.
- Error in one row's own work (detokenizer, stop strings, sending): that row gets an error event; the batch goes on.
- Error while prefilling: the requests in that pass get an error event.
- Error in the shared decode or sampling step: every running row gets an error event and the batch is reset. The loop goes on.
- Shutdown: the GPU loop stops as soon as the stop signal arrives, without waiting for open requests to end; requests that are waiting or running get an error event with code `shutting_down` (a non-stream request answers 503); later submits are refused with 503.

## Known limits

- First come, first served: a long answer keeps its slot until it ends.
- While a long prompt is read, running rows wait one chunk per turn (DECISIONS.md D2).
- Rows are contiguous and copied on join and leave; paging would be the next step for long contexts.
- One model, one Mac.
