# Running and monitoring

Sasta Ollama runs only on my Mac. The model uses the Mac's GPU through MLX: a Linux container on a Mac cannot reach that GPU, and a cloud VM does not have one. So there is no container image and no VM. Only the [recorded demo](https://raghavendra1729-cell.github.io/sasta-ollama/) is online, as static files without a model ([D17](DECISIONS.md#d17-a-recorded-demo-and-no-hosted-model)). My gateway and Diablo run on a VM, and neither has Sasta as a provider there. If the Mac is asleep, off or busy, Sasta is down or slow.

## Run it

The commands are in the [README](../README.md#run-it). For work on the UI, `make dev` runs the API on :8000 and Vite with hot reload on :5173.

The server answers straight away and loads the model in the background. `/health` says `"model_loaded": false` until it is ready, and chat calls get 503 with `Retry-After: 5` in that time. `make start` builds the UI only when it is missing, so after a UI change run `make ui-build` and restart.

Run one GPU job at a time. Two processes that each load the model compete for the same GPU and memory, and the numbers mean nothing.

On Ctrl+C or SIGTERM the GPU loop stops at once and running requests end with an error ([DESIGN.md](DESIGN.md#when-a-part-fails)).

## Settings

They come from `.env` ([.env.example](../.env.example) has all of them).

| Setting | Default | What it does |
|---|---|---|
| `BATCHING` | `on` | `off` serves one request at a time (the baseline for the load test) |
| `MAX_BATCH` | 8 | most requests decoding together |
| `MAX_QUEUE` | 8 | most requests waiting; more get 429 |
| `MAX_CONTEXT_TOKENS` | 8192 | longest prompt plus answer |
| `PREFILL_CHUNK_SIZE` | 512 | prompt positions read per loop turn |
| `PREFILL_CHUNK_BUSY` | 128 | the same limit while other requests are writing |
| `MAX_MESSAGES`, `MAX_MESSAGE_CHARS` | 64, 100000 | cheap size limits checked before tokenizing |
| `MAX_BODY_BYTES` | 1000000 | bigger bodies get 413 |
| `SHARED_SECRET` | empty | when set, every `/v1/*` call and `/metrics` need it |
| `CORS_ORIGINS` | this Mac, ports 8000 and 5173 | web pages at other addresses that may call the server |
| `HOST`, `PORT` | 127.0.0.1, 8000 | bind address; with another port, change the target in `monitoring/prometheus.yml` too |

- **Prefill chunks.** Requests that arrive together share one pass up to `PREFILL_CHUNK_SIZE` positions (rows times the longest prompt); a longer prompt is read alone in chunks of this size. The busy limit is smaller because the writing requests wait for each pass. A smaller value means shorter pauses for them and a slower first token for the one joining.
- **Body size.** The 413 comes early from `Content-Length`, otherwise once the bytes received pass the limit.
- **Secret.** It is sent as `X-Shared-Secret` or `Authorization: Bearer`. With a `HOST` other than `127.0.0.1` or `localhost`, set it too; the server logs a warning when it is empty.
- **Memory.** About 1.75 GB for the model, at most about 2.4 GB of KV cache with these settings ([D7](DECISIONS.md#d7-limits-wait-for-a-slot-429-for-a-full-queue)), at most 1 GB of freed arrays that MLX keeps, and up to 512 MB of prefix cache.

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

Everything here runs on my Mac. The server never calls the gateway or the monitoring, so it works the same when they are stopped. Prometheus fetches the metrics, and Grafana only reads what Prometheus has stored.

## With my gateway on the same Mac

Diablo calls my gateway, and the gateway can use this server as its provider `sasta`. The gateway owns API keys and rate limits per client ([D13](DECISIONS.md#d13-limits-only-protect-this-mac-rate-limiting-belongs-to-the-gateway)).

| Where | Value |
|---|---|
| Base URL, gateway on the Mac itself | `http://localhost:8000/v1` |
| Base URL, gateway in Docker | `http://host.docker.internal:8000/v1` |
| Health check | `GET /health` on the same host; healthy when `status` is `ok` and `model_loaded` is true |
| Model id | `mlx-community/Qwen2.5-3B-Instruct-4bit`, or leave `model` out; any other value gets 404 |
| Secret, if set | `X-Shared-Secret: <SHARED_SECRET>` or `Authorization: Bearer <SHARED_SECRET>` |
| Request id | send `X-Request-Id`; Sasta logs it on every line and sends it back |

Docker Desktop forwards `host.docker.internal` to a server bound to `127.0.0.1`, which I checked, so there is no need to bind to `0.0.0.0`.

`/health` never waits for the GPU, so the gateway's poll works during a batch. A 429 or a 400 with code `unsupported_parameter` tells the gateway to try another provider.

A gateway outside this Mac needs a tunnel to port 8000. Set `SHARED_SECRET` before opening one, and remember that it protects only `/v1/*` and `/metrics`, so the UI, `/health` and FastAPI's `/docs` are public then.

## Metrics

`GET /metrics` returns Prometheus text from the same counters as `/v1/stats`.

| Name | Type | Tells you |
|---|---|---|
| `sasta_build_info` | gauge | always 1; the labels `version`, `model` and `batching` say what is running |
| `sasta_model_loaded` | gauge | 1 when the model is loaded, 0 while it loads or if loading failed |
| `sasta_requests_total` | counter | requests by `status`: `ok`, `error`, `cancelled`, `rejected` (the 429s) |
| `sasta_rejected_requests_total` | counter | 429s by `reason`; `queue_full` is the only one |
| `sasta_tokens_generated_total` | counter | tokens produced; its rate is tokens per second |
| `sasta_active_requests` | gauge | requests in the batch (requests being prefilled are not counted) |
| `sasta_waiting_requests` | gauge | requests in the queue |
| `sasta_max_batch`, `sasta_queue_limit` | gauge | `MAX_BATCH` and `MAX_QUEUE` |
| `sasta_ttft_seconds` | histogram | time to first token |
| `sasta_inter_token_seconds` | histogram | gap between two tokens of one request, first tokens not counted |
| `sasta_prefill_pass_seconds` | histogram | one pass that reads prompt tokens; the running requests wait for it |
| `sasta_prompt_tokens_prefilled_total` | counter | prompt tokens of finished requests that went through the model |
| `sasta_prompt_tokens_cached_total` | counter | prompt tokens of finished requests that the prefix cache supplied |
| `sasta_prefix_cache_hits_total`, `sasta_prefix_cache_misses_total` | counter | prefix-cache lookups |
| `sasta_prefix_cache_entries`, `sasta_prefix_cache_bytes` | gauge | what the prefix cache holds now |
| `sasta_memory_bytes` | gauge | MLX active memory now |
| `sasta_buffer_pool_bytes` | gauge | freed arrays MLX keeps for reuse, on top of the active memory; capped at 1 GB |

While the model loads, or if loading failed, `/metrics` answers 200 with only `sasta_build_info` and `sasta_model_loaded 0`. With a 503, Prometheus would mark the target as down, and "still loading" and "stopped" would look the same. Queue wait and request duration are in the logs.

## Prometheus and Grafana

With the server running and Docker open:

```sh
make monitoring-up      # Grafana on http://127.0.0.1:3005, Prometheus on http://127.0.0.1:9095
make monitoring-down    # stops both and keeps the stored metrics
```

Both come from `monitoring/docker-compose.yml`, listen on `127.0.0.1` only, and use their own project name and ports, so they run next to my gateway's stack. Prometheus reaches the server at `host.docker.internal:8000` every 5 s. Grafana opens without a login, as a viewer; there is no account, so the dashboard is changed in its file. I stop both before a benchmark.

If `SHARED_SECRET` is set, put the secret alone on one line in `monitoring/sasta_token` (git ignores `monitoring/*_token`) and uncomment the `authorization:` block in `monitoring/prometheus.yml`.

The dashboard (`monitoring/grafana/dashboards/sasta.json`) shows how busy the server is, what a user feels (first token, pauses) and memory and cache. A quantile is read from histogram buckets, so it is an estimate. The prefix cache graph is empty until a request with a system prompt arrives.

The alerts (`monitoring/alerts.yml`) appear on Prometheus's Alerts page: server down, model not loaded, requests refused, queue full, requests active but no tokens, and more than 6 GB of memory, which is above what the default limits allow together.

## Logs

One JSON object per line on stdout, level from `LOG_LEVEL`. There is no log file. Prompts and answers are never logged. A chat request leaves these lines with the same `request_id`, which is also the `X-Request-Id` response header:

| `msg` | Extra fields |
|---|---|
| `request queued` | `prompt_tokens`, `max_tokens`, `waiting` |
| `request finished` | `finish_reason` (`cancelled` when the client left), token counts, `queue_wait_ms`, `ttft_ms`, `tpot_ms`, `p95_itl_ms`, `total_ms`, `decode_tps` |
| `request failed`, instead of finished | `error`, `prompt_tokens`, `decode_tokens` |
| `request` | `method`, `path`, `status`, `duration_ms` |

To follow one request:

```sh
make start | tee /tmp/sasta.log
grep req_50a3b5ce0adf /tmp/sasta.log
```

## When something breaks

| What you see | What to do |
|---|---|
| `/health` says `"status": "error"` | The model failed to load. Read the reason in the server log, fix `.env` and restart. |
| Chat returns 503 for a long time | The model is still loading (first download) or failed; check `/health`. |
| Many 429s | The queue is full. Send fewer at once, or raise `MAX_QUEUE`. |
| Answers look like nonsense after an engine change | Run `make test-gpu`; the sanity set and the same-answer tests catch padding and mask mistakes. |
| Every request in a batch fails at once | The shared step raised. The traceback is in the log next to the request ids. |
| Far fewer tokens per second than in [TESTING.md](TESTING.md) | Something else uses the GPU or the memory bandwidth. Check Activity Monitor. |

More about four of these:

- **Failed load.** The reason is usually a wrong `MODEL_ID` or no network on the first download.
- **429s.** The queue fills when requests arrive faster than the server reads their prompts, or when every slot is busy with a long answer. A sudden burst can fill it while slots are still free, because requests wait there until the prompts in front of them have been read.
- **A whole batch fails.** The batch is reset on purpose ([D10](DECISIONS.md#d10-failures-stay-as-small-as-they-can)).
- **Slow.** The other program can be another model, a big build or a video.

## CI

`.github/workflows/ci.yml` runs on pushes to `main` and on pull requests.

- `check` on macOS, because the server is for Apple Silicon: ruff, pytest on the fake model, `pip-audit`.
- `frontend` on Linux: the UI build, its tests, `npm audit --audit-level=high`.
- `pages` on Linux, only on a push to `main` and only when the other two have passed: it publishes the recorded demo that `frontend` has built. It is the only job that may write to GitHub Pages, and no job may write to the repo.
- The actions are pinned by commit sha, and Dependabot opens weekly update pull requests.
