# Design

A FastAPI server runs `mlx-community/Qwen2.5-3B-Instruct-4bit` on the Mac's GPU through MLX. The prefill and decode loop, the batch KV cache, the prefix cache and the OpenAI-compatible API are my code; the Qwen2 model code and the tokenizer are mlx-lm's. A React UI is served from the same port. The reasons behind each choice are in [DECISIONS.md](DECISIONS.md).

## The parts

```mermaid
flowchart TB
    C["Client: UI, openai client or gateway"] -->|"POST /v1/chat/completions"| M["Middleware<br/>request id, body size"]
    M --> R["Route: api/chat.py<br/>secret, fields, model name, queue room"]
    R -->|"worker thread"| K["Build the request: completions.py<br/>chat template, tokens, prefix key"]
    K -->|"submit: context limit, queue limit"| Q[("Waiting queue<br/>MAX_QUEUE")]
    subgraph T["GPU thread: scheduler.py"]
        A["Admit a group that fits"] --> P["Prefill: engine.py<br/>a group in one pass, or one chunk"]
        P -->|"finished prompt is a new row"| B[("Batch KV cache: batch.py<br/>MAX_BATCH rows")]
        B <--> D["Decode: one step for all rows<br/>engine.py, sampler.py"]
        P <--> X[("Prefix cache: prefix_cache.py")]
        D --> O["Per row: text, stop strings, limits<br/>stops.py"]
        O -->|"next turn"| A
    end
    Q --> A
    O -->|"token, done and error events"| E["One asyncio queue per request"]
    E --> F["JSON or SSE"]
    F --> C
    H["GET /health, /v1/stats, /metrics"] -.->|"reads counters under a short lock"| T
```

| Folder under `backend/app/` | What it does |
|---|---|
| `api/` | Everything HTTP: routes, checks that answer with a status code, SSE, client disconnect, body size, request id, shared secret |
| `services/` | The engine, which never sees HTTP: the loop (`scheduler.py`), model calls and prefill (`engine.py`), the batch cache (`batch.py`), sampling (`sampler.py`), text and stop strings (`stops.py`), the prefix cache, loading the model in the background (`model_host.py`), counters and Prometheus text |
| `schemas/`, `errors.py`, `config.py` | The request model and the OpenAI fields I refuse, the error shape, every setting |

Outside the backend: `frontend/` is the UI, `scripts/` the load test and the checks, `bench/` the questions and the result files, `monitoring/` Prometheus and Grafana.

## One request

1. Middleware gives the request an id and stops a body that is too big. The route checks the secret (if one is set) and the body. Fields that would change the answer and are not implemented get 400 (`unsupported_parameter`); the model name, `n`, message count and size are checked, and a full queue is refused with 429 before any tokenizing.
2. The prompt is rendered with the chat template and tokenized in a worker thread. If it starts with a system message, its tokens become the prefix-cache key.
3. `scheduler.submit` checks the context limit (400 if the prompt does not fit, `max_tokens` lowered if only the answer does not fit) and the queue, then wakes the GPU thread.
4. The GPU thread admits it with whatever else is waiting and fits, prefills it (from a prefix-cache clone on a hit), adds it to the batch, and from then on produces one token for it per decode step.
5. Every token goes back as an event through `loop.call_soon_threadsafe` into the request's asyncio queue. The route turns events into OpenAI chunks or one JSON body.
6. If the client goes away, the route sets the request's cancel flag; the loop drops the row at its next step.

## The loop

One thread owns the model and the batch. Each turn:

1. Drop cancelled requests from the waiting queue.
2. Admit, if nothing is being prefilled and a slot is free: take waiting requests in order of arrival while they fit the free slots and the prefill budget (rows times the longest prompt; 512 positions, or 128 while other rows are writing) and share the same prefix-cache situation. At least one is always taken.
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

A thread-safe LRU of system-prompt KV caches (8 entries, 512 MB, 5 minute TTL). A request whose system prompt is cached starts from a clone and prefills only the rest. On a miss, a prompt that is read alone stops once at the end of the system prompt and saves the cache there; in a group, that part is copied out of the finished cache, so the entry does not keep the whole group's arrays in memory. Per-row positions are what make a cached entry usable by any row.

## When a part fails

| What fails | What the client sees | What happens to the others |
|---|---|---|
| Bad input | 400, 404 for an unknown model, 413 for a big body | nothing, it never reaches the GPU thread |
| Full queue | 429 with `Retry-After: 2` | nothing |
| Model not loaded, or loading failed | 503 with `Retry-After: 5` | the same for everyone; `/health` and `/metrics` still answer |
| Client goes away | nothing | the row leaves the batch at the next step |
| One row's own work (text, stop strings, sending) | an error event | the batch goes on |
| A prefill pass | an error event for the requests in that pass | the running rows go on |
| The shared decode or sampling step | an error event for every running row | the batch is reset and the loop goes on |
| Shutdown | an error event with code `shutting_down`, or 503 without streaming | the GPU loop stops at once and does not wait for open requests; new requests get 503 |
