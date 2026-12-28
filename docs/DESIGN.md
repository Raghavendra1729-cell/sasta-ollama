# Design

A FastAPI server runs `mlx-community/Qwen2.5-3B-Instruct-4bit` on the Mac's GPU through MLX. The Qwen2 model code and the tokenizer are mlx-lm's. The loop, the batch KV cache, the prefix cache and the OpenAI-compatible API are mine. A React UI is served from the same port. The reasons behind each choice are in [DECISIONS.md](DECISIONS.md).

## The parts

```mermaid
flowchart TB
    C["Client: UI, openai<br/>client or gateway"]
    L["Event loop, api/:<br/>middleware.py<br/>chat.py<br/>system.py"]
    W["Worker thread:<br/>completions.py<br/>chat template,<br/>tokens, prefix key"]
    G["GPU thread:<br/>scheduler.py<br/>engine.py<br/>sampler.py<br/>stops.py"]
    X[("prefix_cache.py<br/>system prompts")]
    B[("batch.py<br/>KV cache of the<br/>running rows")]
    C <-->|"JSON or SSE"| L
    L <-->|"build the request"| W
    L -->|"waiting queue,<br/>at most MAX_QUEUE"| G
    G -->|"events, one asyncio<br/>queue per request"| L
    L -.->|"counters, under<br/>a short lock"| G
    G <--> X
    G <--> B
```

Three kinds of threads share the work, and only the GPU thread touches the model. The two queues in the middle are the only way a request goes in and its tokens come out, so a slow client never holds up the GPU.

| Under `backend/app/` | What it does |
|---|---|
| `api/` | Everything HTTP: routes, checks, SSE, body size, request id, shared secret |
| `services/scheduler.py` | The loop. Nothing in `services/` ever sees HTTP |
| `services/engine.py`, `batch.py` | Model calls and prefill, the batch cache |
| `services/sampler.py`, `stops.py` | Picking tokens, text and stop strings |
| `services/prefix_cache.py` | Saved system prompts |
| `services/model_host.py` | Loads the model in the background |
| `services/metrics.py`, `prometheus.py` | Counters and the Prometheus text |
| `schemas/`, `errors.py`, `config.py` | The request model and the OpenAI fields I refuse, the error shape, every setting |

Outside the backend: `frontend/` is the UI, `scripts/` the load test and the checks, `bench/` the questions and the result files, `monitoring/` Prometheus and Grafana.

## One request

This is a streamed request that passes every check.

```mermaid
sequenceDiagram
    participant C as Client
    participant R as Route (chat.py)
    participant W as Worker thread
    participant G as GPU thread (scheduler.py)
    C->>R: POST /v1/chat/completions
    Note over R: secret, model loaded, fields,<br/>model name, sizes, room in the queue
    R->>W: build_gen_request
    Note over W: chat template, tokens, prefix key
    W-->>R: GenRequest
    R->>G: submit, which wakes the loop
    Note over R,G: context limit and queue room,<br/>checked before it is queued
    R-->>C: 200 and the role chunk
    Note over G: wait for a slot, prefill,<br/>join the batch
    loop every decode step
        G-->>R: TokenEvent
        R-->>C: SSE chunk, if there is text to send
    end
    alt the answer ends
        G-->>R: DoneEvent
        R-->>C: finish chunk, usage if asked, [DONE]
    else the client leaves first
        C--xR: connection closed
        R->>G: set the cancel flag
        Note over G: the row leaves the batch<br/>at the next step
    end
```

The 200 goes out before the first token exists. So a problem found by a check is a normal HTTP error, and a problem after that point is an error event inside the stream. Without `stream`, the route collects the same events and answers once with JSON.

- **Checks.** The cheap ones come first, and tokenizing runs in a worker thread ([D14](DECISIONS.md#d14-cheap-checks-before-tokenizing)). `submit` looks at the queue once more, because it may have filled up in the meantime.
- **Way back.** The GPU thread hands each event over with `loop.call_soon_threadsafe` and never waits for the client.
- **Client gone.** With `stream`, a closed connection stops the response generator, and that sets the cancel flag at once. Without it, the route looks for a closed connection every 0.25 s. A cancelled request that is still waiting or in prefill is dropped too.

## Joining and leaving a running batch

This is the main idea of the project. The batch is not fixed: a request joins as soon as its prompt is read, and a finished one gives its slot away while the others are in the middle of their answers. An example with `MAX_BATCH=3`, where each column is one forward pass on the GPU:

```text
GPU pass          1   2   3   4   5   6   7   8   9  10  11
A                 R   w   w   .   w   .   w   w   .   w   w
B                 R   w   w   .   w   .   w   x
C (long prompt)               R   .   R   w   w   .   w   w
D                                 q   q   q   q   R   w   w

R  its prompt is read          q  in the waiting queue
w  writes one token            x  computed, then thrown away
.  waits for this pass
```

- A and B arrive together, so one pass reads both prompts. After that, one pass writes a token for each of them.
- C joins while A and B are writing. Its prompt is read in two pieces, with a step for A and B in between, so they pause twice for a short time and not once for a long time.
- D has to wait, because A, B and C hold the three slots. B writes its last token in pass 7. Pass 8 had already started by then, so B's part of it is wasted, and D gets the slot in pass 9.

With one request at a time, D would wait until A, B and C had all finished.

## The loop

One thread owns the model and the batch. This is one turn:

```mermaid
flowchart TB
    S["Drop cancelled<br/>requests, admit<br/>what fits"] --> P{"Anything<br/>in prefill?"}
    P -->|"yes"| E["Read and send<br/>step n"]
    E -->|"a group"| G["One padded pass<br/>for all of them"]
    E -->|"one request"| K["One chunk<br/>of its prompt"]
    G --> J["Finished prompts<br/>become new rows"]
    K -->|"last chunk"| J
    K -->|"more to read"| D
    J --> D{"Any rows<br/>to decode?"}
    P -->|"no"| D
    D -->|"yes"| N["Start step n+1,<br/>read and send<br/>step n if it was<br/>not sent yet"]
    N --> Z["Sleep if there is<br/>nothing to do"]
    D -->|"no"| Z
    Z -->|"next turn"| S
```

Every turn that reads prompt tokens also runs a decode step, so a long prompt never stops the running rows for more than one chunk at a time.

- **Admit.** Only when nothing is in prefill and a slot is free. Requests are taken in order of arrival while they fit the free slots and the prefill budget, which is rows times the longest part still to read: 512 positions, or 128 while other rows are writing. In one group all start from the same cached system prompt, or none does. At least one request is always taken, so a prompt over the budget is read alone in chunks.
- **Prefill.** Step n, if one is in flight, is sent first, so a slow pass never holds back tokens that are already computed. Then the pass reads every prompt token except the last, which becomes the new row's input for the next decode step ([D3](DECISIONS.md#d3-prefill-never-computes-the-output-head)).
- **Decode, one step ahead.** Step n+1 starts from step n's tokens while they are still an `mx.array`, plus the last prompt token of any row that joined. Then one `.tolist()` reads step n, and while the GPU works each token becomes text and is checked for stop strings, the end token, `max_tokens` and cancel. Rows that are finished leave the batch ([D4](DECISIONS.md#d4-decode-runs-one-step-ahead-of-the-cpu)).
- **Sleep.** The thread waits on a condition variable, and `submit` wakes it.

A decode step is one forward pass of shape `(rows, 1)` and one sampling graph for all rows ([D5](DECISIONS.md#d5-one-sampling-graph-for-the-whole-batch)).

A request is in one of three lists, `_waiting`, `_prefilling` or `_active`, and `/v1/stats` shows them. It can be cancelled or fail in each of them. It ends exactly once: with a `DoneEvent` whose `finish_reason` is `stop`, `length` or `cancelled`, or with an `ErrorEvent`.

## The batch KV cache

The model's attention code touches its cache through three things, and `BatchLayerCache` provides exactly those for one layer:

- `offset`: an array with each row's real length. `mx.fast.rope` accepts an array, so each row's new token gets the position it would have alone. That is also why any row can start from a cached system prompt.
- `update_and_fetch(keys, values)`: adds the new column on the right. The arrays have the shape `(rows, 2 heads, columns, 128)`, float16 on the real model.
- `make_mask(1)`: `(rows, 1, 1, columns + 1)` booleans, false on each row's padding. It is one column wider because the new token's column is appended before attention. Only decode uses it; prefill runs on a plain mlx-lm cache.

Example with three rows of real lengths 3, 7 and 5 (`.` is padding, `x` a real token):

```text
row 0   . . . . x x x     left_pad 4, offset 3
row 1   x x x x x x x     left_pad 0, offset 7
row 2   . . x x x x x     left_pad 2, offset 5
```

- **Adding a row.** If it is shorter than the batch, pad it on the left. If it is longer, pad every existing row on the left by the difference.
- **Removing rows.** Drop them, then cut off the padding columns that every remaining row now has.

`Batch` does this across all 36 layers, building the new arrays first and assigning them only when every layer is done. They stay lazy and are computed with the next decode step. [D1](DECISIONS.md#d1-my-own-batch-kv-cache-left-padding-a-position-per-row) says what the padding costs.

## Group prefill

Requests that are read together are right-padded to the longest and run on one plain mlx-lm `KVCache`. The causal mask means a real token never sees the padding after it. Afterwards each row's real columns are cut out, and `Batch.add_row` left-pads them into the running batch like any other join. On a [prefix hit](#prefix-cache), the cached prefix is first repeated once per row.

## Prefix cache

It keeps the KV cache of system prompts, so later requests with the same system prompt do not read it again. The key is the tokens of the system message. A request without one, or with `use_prefix_cache` false, does not use the cache. Requests that bring the same new system prompt at the same moment still read it together, in one pass.

```mermaid
flowchart TB
    L{"System prompt<br/>in the cache?"}
    L -->|"hit"| H["Start from a copy,<br/>read only the rest"]
    L -->|"miss, read alone"| A["Read the system<br/>prompt, save it,<br/>then read the rest"]
    L -->|"miss, read in a group"| G["Read the whole<br/>prompts in one<br/>pass, then cut the<br/>system part out"]
    A --> S[("Saved entry with<br/>its own memory")]
    G --> S
    S -->|"not used for 5 minutes"| X["Removed"]
    S -->|"over 8 entries or 512 MB:<br/>least recently used first"| X
```

- Both kinds of miss save a copy and not a view, so an entry does not keep a whole group's arrays in memory ([INCIDENTS.md](INCIDENTS.md#the-prefix-cache-held-more-memory-than-it-counted)).
- If the entry is removed between admitting a group and reading it, and the full prompts no longer fit the budget, the group goes back to the front of the queue.

## When a part fails

| What fails | What the client sees | What happens to the others |
|---|---|---|
| Bad input | 400, 404 for an unknown model, 413 for a big body | nothing, it never reaches the GPU thread |
| Full queue | 429 with `Retry-After: 2` | nothing |
| Model not loaded, or loading failed | 503 with `Retry-After: 5` | the same for everyone; `/health` and `/metrics` still answer |
| Client goes away | nothing | the row leaves the batch at the next step |
| One row's own work (text, stop strings) | an error event | the batch goes on |
| A prefill pass | an error event for the requests in that pass | the running rows go on |
| The shared decode or sampling step | an error event for every running row | the batch is reset and the loop goes on |
| Shutdown | an error event with code `shutting_down` | the GPU loop stops at once and does not wait for open requests; new requests get 503 |

An error event is part of the stream. Without `stream` the same failure is a 500, or 503 at shutdown.
