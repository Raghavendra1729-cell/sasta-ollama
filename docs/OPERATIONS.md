# Running and monitoring

Sasta Ollama runs only on my Mac. The model uses the Mac's GPU through MLX: a Linux container on a Mac cannot reach that GPU, and a cloud VM does not have one. So there is no container image and no VM. Only the [recorded demo](https://raghavendra1729-cell.github.io/sasta-ollama/) is online, as static files without a model ([D17](DECISIONS.md#d17-a-recorded-demo-and-no-hosted-model)).

## Run it

The commands are in the [README](../README.md#run-it). For work on the UI, `make dev` runs the API on :8000 and Vite with hot reload on :5173. `make start` builds the UI only when it is missing, so run `make ui-build` after a UI change.

The server answers straight away and loads the model in the background. `/health` says `"model_loaded": false` until it is ready, and chat calls get 503 in that time. On Ctrl+C or SIGTERM the GPU loop stops at once and running requests end with an error ([DESIGN.md](DESIGN.md#when-a-part-fails)).

Run one GPU job at a time. Two processes that each load the model compete for the same GPU and memory, and the numbers mean nothing.

## Settings

They come from `.env` ([.env.example](../.env.example) has all of them).

| Setting | Default | What it does |
|---|---|---|
| `BATCHING` | `on` | `off` serves one request at a time (the baseline for the load test) |
| `MAX_BATCH` | 8 | most requests decoding together |
| `MAX_QUEUE` | 8 | most requests waiting; more get 429 |
| `MAX_CONTEXT_TOKENS` | 8192 | longest prompt plus answer |
| `PREFILL_CHUNK_SIZE` | 512 | prompt positions read per loop turn |
| `PREFILL_CHUNK_BUSY` | 128 | the same limit while other requests are writing; a smaller one means shorter pauses for them and a later first token for the one joining ([D2](DECISIONS.md#d2-prefill-requests-that-arrive-together-share-one-forward-pass)) |
| `MAX_MESSAGES`, `MAX_MESSAGE_CHARS` | 64, 100000 | size limits checked before tokenizing |
| `MAX_BODY_BYTES` | 1000000 | bigger bodies get 413 |
| `SHARED_SECRET` | empty | when set, every `/v1/*` call and `/metrics` need it |
| `CORS_ORIGINS` | this Mac, ports 8000 and 5173 | web pages at other addresses that may call the server |
| `HOST`, `PORT` | 127.0.0.1, 8000 | bind address; with another port, change the target in `monitoring/prometheus.yml` too |

- **Secret.** With a `HOST` other than `127.0.0.1` or `localhost`, set `SHARED_SECRET` too. The server logs a warning when it is empty.
- **Memory.** With these settings the model takes about 1.75 GB, the KV cache of the running rows at most about 2.4 GB ([D7](DECISIONS.md#d7-limits-wait-for-a-slot-429-for-a-full-queue)), the freed arrays that MLX keeps at most 1 GB, and the prefix cache at most 512 MB.

## What connects to the server

```mermaid
flowchart TB
    U["Browser or<br/>openai client"] -->|"UI and /v1"| S["Sasta Ollama<br/>127.0.0.1:8000"]
    G["My gateway, on the<br/>Mac or in Docker"] -->|"chat and /health"| S
    subgraph K["Docker: make monitoring-up"]
        F["Grafana<br/>127.0.0.1:3005"] -->|"queries"| P["Prometheus<br/>127.0.0.1:9095"]
    end
    P -->|"/metrics every 5 s"| S
```

Everything here runs on my Mac. The server never calls the gateway or the monitoring, so it works the same when they are stopped.

## With my gateway on the same Mac

On my Mac the gateway can use this server as its provider `sasta`. The gateway that is online runs on a VM and does not have it. Keys and rate limits per client are the gateway's job ([D13](DECISIONS.md#d13-limits-only-protect-this-mac-rate-limiting-belongs-to-the-gateway)).

- **Base URL.** `http://localhost:8000/v1`, or `http://host.docker.internal:8000/v1` when the gateway runs in Docker. Docker Desktop forwards that name to a server bound to `127.0.0.1`, which I checked, so there is no need to bind to `0.0.0.0`.
- **Model.** `mlx-community/Qwen2.5-3B-Instruct-4bit`, or no `model` at all. Any other value gets 404.
- **Health check.** `GET /health` never waits for the GPU, so the gateway's poll works during a batch. It answers 200 as soon as the server runs. While the model loads, chat gets 503 and the gateway tries its next provider, as it does after a 429 or a 400.
- **Secret and request id.** The headers are in [API.md](API.md). The gateway's `X-Request-Id` is on every log line here.

A gateway outside this Mac needs a tunnel to port 8000. Set `SHARED_SECRET` before opening one. It protects only `/v1/*` and `/metrics`, so the UI, `/health` and FastAPI's `/docs` are public then.

## Metrics

`GET /metrics` returns Prometheus text from the same counters as `/v1/stats`.

| Name | Type | Tells you |
|---|---|---|
| `sasta_build_info` | gauge | always 1; the labels `version`, `model` and `batching` say what is running |
| `sasta_model_loaded` | gauge | 1 when the model is loaded, 0 while it loads or if loading failed |
| `sasta_requests_total` | counter | requests by `status`: `ok`, `error`, `cancelled`, `rejected` (the 429s) |
| `sasta_rejected_requests_total` | counter | 429s by `reason`; `queue_full` is the only one |
| `sasta_tokens_generated_total` | counter | tokens produced; its rate is tokens per second |
| `sasta_active_requests`, `sasta_waiting_requests` | gauge | requests in the batch, requests in the queue |
| `sasta_max_batch`, `sasta_queue_limit` | gauge | `MAX_BATCH` and `MAX_QUEUE` |
| `sasta_ttft_seconds` | histogram | time to first token |
| `sasta_inter_token_seconds` | histogram | gap between two tokens of one request |
| `sasta_prefill_pass_seconds` | histogram | one pass that reads prompt tokens; the running requests wait for it |
| `sasta_prompt_tokens_prefilled_total`, `sasta_prompt_tokens_cached_total` | counter | prompt tokens of finished requests that the model read, and those that came from the prefix cache |
| `sasta_prefix_cache_hits_total`, `sasta_prefix_cache_misses_total` | counter | prefix-cache lookups |
| `sasta_prefix_cache_entries`, `sasta_prefix_cache_bytes` | gauge | what the prefix cache holds now |
| `sasta_memory_bytes`, `sasta_buffer_pool_bytes` | gauge | MLX's active memory, and the freed arrays it keeps on top of that |

While the model loads, or if loading failed, `/metrics` answers 200 with only `sasta_build_info` and `sasta_model_loaded 0`. With a 503, Prometheus would mark the target as down, and "still loading" and "stopped" would look the same. Queue wait and request duration are in the logs.

## Prometheus and Grafana

With the server running and Docker open:

```sh
make monitoring-up      # Grafana on http://127.0.0.1:3005, Prometheus on http://127.0.0.1:9095
make monitoring-down    # stops both and keeps the stored metrics
```

Both listen on `127.0.0.1` only and have their own project name and ports, so they run next to my gateway's stack. Grafana opens without a login, as a viewer, so the dashboard is changed in its file. I stop both before a benchmark.

If `SHARED_SECRET` is set, put the secret alone on one line in `monitoring/sasta_token` (git ignores it) and uncomment the `authorization:` block in `monitoring/prometheus.yml`.

- **Dashboard** (`monitoring/grafana/dashboards/sasta.json`): how busy the server is, what a user feels (first token, pauses), memory and cache. A quantile is read from histogram buckets, so it is an estimate. The prefix cache graph is empty until a request with a system prompt arrives.
- **Alerts** (`monitoring/alerts.yml`, on Prometheus's Alerts page): server down, model not loaded, requests refused, queue full, requests active but no tokens, and more than 6 GB of memory, which is above what the default limits allow together.

## Logs

One JSON object per line on stdout, level from `LOG_LEVEL`. There is no log file, and prompts and answers are never logged. A chat request leaves these lines with the same `request_id`:

| `msg` | Extra fields |
|---|---|
| `request queued` | `prompt_tokens`, `max_tokens`, `waiting` |
| `request finished` | `finish_reason` (`cancelled` when the client left), token counts, `queue_wait_ms`, `ttft_ms`, `tpot_ms`, `p95_itl_ms`, `total_ms`, `decode_tps` |
| `request failed`, instead of finished | `error`, `prompt_tokens`, `decode_tokens` |
| `request` | `method`, `path`, `status`, `duration_ms` |

To follow one request, search for the `X-Request-Id` of its response:

```sh
make start | tee /tmp/sasta.log
grep req_50a3b5ce0adf /tmp/sasta.log
```

## When something breaks

| What you see | Why, and what to do |
|---|---|
| `/health` says `"status": "error"` | The model failed to load, usually because of a wrong `MODEL_ID` or no network on the first download. Read the reason in the server log, fix `.env` and restart. |
| Chat returns 503 for a long time | The model is still loading (first download) or failed; check `/health`. |
| Many 429s | The queue is full: requests arrive faster than their prompts are read, or every slot is busy with a long answer. A sudden burst can fill it while slots are still free. Send fewer at once, or raise `MAX_QUEUE`. |
| Every request in a batch fails at once | The shared step raised, and the batch is reset on purpose ([D10](DECISIONS.md#d10-failures-stay-as-small-as-they-can)). The traceback is in the log next to the request ids. |
| Answers look like nonsense after an engine change | Run `make test-gpu`; the sanity set and the same-answer tests catch padding and mask mistakes. |
| Far fewer tokens per second than in [TESTING.md](TESTING.md) | Something else uses the GPU or the memory bandwidth, for example another model, a big build or a video. Check Activity Monitor. |

## CI

`.github/workflows/ci.yml` runs on pushes to `main` and on pull requests.

- `check` on macOS, because the server is for Apple Silicon: ruff, pytest on the fake model, `pip-audit`.
- `frontend` on Linux: the UI build, its tests, `npm audit --audit-level=high`.
- `pages`, only on a push to `main` and only when the other two have passed: it publishes the recorded demo that `frontend` has built. It is the only job that may write to GitHub Pages, and no job may write to the repo.

The actions are pinned by commit sha, and Dependabot opens weekly update pull requests.
