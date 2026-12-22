# Running and monitoring

Sasta Ollama is local only. It runs on my Mac and is not deployed anywhere: there is no VM, no container image, no registry and no deploy workflow. My gateway and Diablo run on an Oracle Cloud VM, and neither of them has Sasta as a provider there. This page says how I run and watch it on the Mac. Where a section holds a snippet that is not a file in this repo (the launchd plist, a tunnel, a Trivy job), it says so; I have not run those snippets.

## 1. Where this runs and why

It runs on an Apple Silicon Mac only. The model runs on MLX, which needs the Apple GPU. That rules out Docker (a Linux container on a Mac cannot reach the Apple GPU) and a cloud VM (no Apple GPU there). So there is no Dockerfile and no container image in this repo.

For a demo this means the server is on my laptop. If the Mac is asleep, off or busy, the demo is down or slow. A hosted gateway cannot reach it unless I open a tunnel (section 3), and I have not opened one. The Mac sleeping during a request fails that request; the server keeps running (RUNBOOK.md).

Binding comes from `.env`: `HOST` (default `127.0.0.1`) and `PORT` (default `8000`). On loopback `SHARED_SECRET` can stay empty. If `HOST` is anything other than loopback, or if the server is reached through a tunnel, `SHARED_SECRET` must be set. When it is set, every `/v1/*` call and `/metrics` need `X-Shared-Secret` or `Authorization: Bearer`. `/health` does not need it. If the bind is not loopback and the secret is empty, the server logs this warning at start: `HOST=<host> is not loopback and SHARED_SECRET is empty`.

### Running with the gateway on this Mac

A chat agent called Diablo calls my gateway project, and the gateway routes to this server as its provider `sasta`, so the path is Diablo -> gateway -> Sasta. The gateway owns keys and per-client rate limits (DECISIONS.md D13). Values for the connected setup:

| Where | Value |
|---|---|
| Sasta `.env` | `HOST=127.0.0.1`, `PORT=8000`, `SHARED_SECRET=` (empty) or a long random string if you want the gateway to prove itself |
| Gateway, running on the host | base URL `http://localhost:8000/v1` |
| Gateway, running in Docker | base URL `http://host.docker.internal:8000/v1` |
| Gateway health check | `GET http://localhost:8000/health` (or the `host.docker.internal` form); healthy when `status` is `ok` and `model_loaded` is true |
| Model id the gateway sends | `mlx-community/Qwen2.5-3B-Instruct-4bit` (or leave `model` out); any other value gets 404 |
| Secret, if set | `X-Shared-Secret: <SHARED_SECRET>` or `Authorization: Bearer <SHARED_SECRET>` (an OpenAI client's `api_key`) |
| Request id | send `X-Request-Id`; Sasta logs it on every line and echoes it back |

I checked on this Mac that a Docker container reaches a server bound to `127.0.0.1` through `host.docker.internal` (Docker Desktop forwards it), so Sasta does not need to bind to `0.0.0.0`. If you do bind to a non-loopback address, set `SHARED_SECRET`; the server logs a warning at start when it is bound publicly without one.

`/health` is cheap: it reads a few counters under a short lock and never waits for the GPU thread, so the gateway's poll keeps working while a batch is decoding. The OpenAI `user` and `metadata` fields are ignored. Fields that would change the answer and that I do not implement (`response_format` other than text, `tools`, `logprobs`, `seed`, penalties, `logit_bias`) get a 400 with code `unsupported_parameter`, so the gateway can send that request to another provider.

When Sasta is busy it answers 429 with `Retry-After: 2`; the gateway should treat that as "try the next provider". When it is stopped, the health check fails and the gateway skips it.

### What CI does

CI is `.github/workflows/ci.yml`, on every push and pull request. It checks the code; it does not build an image or deploy anything.

- `check`, on `macos-15` with a 30 minute timeout (MLX needs Apple silicon): Python 3.13, `ruff check backend scripts`, `ruff format --check backend scripts`, `pytest`, `pip-audit`.
- `frontend`, on `ubuntu-latest`: Node 24, `npm ci && npm run build`, `npm test`, `npm audit --audit-level=high`, all in `frontend/`.
- The actions are pinned by commit sha, and `.github/dependabot.yml` asks for weekly update pull requests for the actions, the Python dependencies in `backend/` and the npm dependencies in `frontend/`.

## 2. Keeping it running on the Mac

Start it by hand:

    make setup      once: venv, packages, UI build, .env
    make start      API and built UI on http://127.0.0.1:8000

`make start` builds the UI first if `frontend/dist/index.html` is missing. After a UI change, rebuild with `make ui-build` (`npm ci && npm run build` in `frontend/`) and restart. The server serves the built UI at `/`.

Logs are JSON lines on stdout, one `request_id` per line, level from `LOG_LEVEL`. The server writes no log file of its own. With `make start` they land in the terminal; to keep them, redirect stdout (see the plist below).

On shutdown (Ctrl+C or SIGTERM) the GPU loop stops at once and does not wait for open requests. Requests that are waiting or running get an error event with code `shutting_down`; a non-stream request gets 503; new requests are refused with 503 (DESIGN.md).

Memory: I have not measured the whole process (RSS). The load test files record MLX active memory sampled from `/v1/stats`; the README gives those ranges. DECISIONS.md D7 gives a worst case computed from the settings, not measured: about 2.4 GB of KV cache at the default `MAX_BATCH` and `MAX_CONTEXT_TOKENS`, on top of the 1.75 GB model. `sasta_memory_bytes` and `memory_gb` in `/v1/stats` show the real value.

### Start at login with launchd (a snippet, not a file in the repo)

Save as `~/Library/LaunchAgents/local.sasta-ollama.plist`. Replace `/Users/me/Sasta Ollama` with the real path. The server reads `.env` from the project root, so settings stay there.

    <?xml version="1.0" encoding="UTF-8"?>
    <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
    <plist version="1.0">
    <dict>
      <key>Label</key><string>local.sasta-ollama</string>
      <key>WorkingDirectory</key><string>/Users/me/Sasta Ollama</string>
      <key>ProgramArguments</key>
      <array>
        <string>/Users/me/Sasta Ollama/.venv/bin/python</string>
        <string>-m</string>
        <string>app.main</string>
      </array>
      <key>EnvironmentVariables</key>
      <dict><key>PYTHONPATH</key><string>backend</string></dict>
      <key>RunAtLoad</key><true/>
      <key>KeepAlive</key><true/>
      <key>StandardOutPath</key><string>/Users/me/Library/Logs/sasta-ollama.log</string>
      <key>StandardErrorPath</key><string>/Users/me/Library/Logs/sasta-ollama.err</string>
    </dict>
    </plist>

Load it with `launchctl load ~/Library/LaunchAgents/local.sasta-ollama.plist` and remove it with `launchctl unload` on the same file. Run `make ui-build` once before, since this does not go through `make start`. Do not run it together with a hand-started server: two processes on one port, and two models on one GPU.

## 3. Reaching it from a hosted gateway

There is no tunnel set up. To let a gateway outside this Mac use Sasta, start a tunnel (Tailscale Funnel or Cloudflare Tunnel) to port 8000, set `SHARED_SECRET`, and give the gateway the tunnel URL and the secret. Never open a tunnel without the secret.

Settings on both sides:

| Where | Value |
|---|---|
| Sasta `.env` | `HOST=127.0.0.1` (the tunnel runs on the Mac and connects to loopback), `PORT=8000`, `SHARED_SECRET=` a long random string |
| Tunnel | forwards to `http://127.0.0.1:8000` |
| Gateway base URL | `https://<tunnel host>/v1` |
| Gateway secret | `X-Shared-Secret: <SHARED_SECRET>` or `Authorization: Bearer <SHARED_SECRET>` |
| Gateway health check | `GET https://<tunnel host>/health`, healthy when `status` is `ok` and `model_loaded` is true |

The UI at `/` and `/health` are then also public. The secret protects `/v1/*` and `/metrics` only. Keep 429 handling in the gateway as in section 1.

## 4. Dependency scan with Trivy

CI (`.github/workflows/ci.yml`) has no Trivy step. It runs `pip-audit` on the Python dependencies and `npm audit --audit-level=high` in `frontend/`. Trivy is not part of this repo. If I add it, this job goes under `jobs:` in the workflow:

    trivy:
      runs-on: ubuntu-latest
      steps:
        - uses: actions/checkout@v4
        - uses: aquasecurity/trivy-action@master
          with:
            scan-type: fs
            scan-ref: .
            severity: HIGH,CRITICAL
            exit-code: "1"
            ignore-unfixed: true

Pin the action to a release tag instead of `master` when adding it.

There is no container image, so there is nothing for `trivy image` to scan. Locally (Trivy installed, for example `brew install trivy`):

    trivy fs .          Python and npm dependencies (requirements files, package-lock.json)
    trivy config .      the workflow files

For a finding, I bump the dependency first. If I cannot, I would add the ID to a `.trivyignore` at the repo root (the file does not exist) with a reason and a date, one ID per line:

    # 2026-12-15: used only in tests, no fix released yet. Look again by 2027-01-15.
    CVE-0000-00000

## 5. Metrics endpoint

`GET /metrics` returns Prometheus text from `backend/app/services/prometheus.py`. Every value is one the server already kept for `/v1/stats`; I added no timing to the GPU loop.

| Name | Type | Labels | Tells you |
|---|---|---|---|
| `sasta_build_info` | gauge | `version`, `model`, `batching` | always 1; the labels say what is running |
| `sasta_model_loaded` | gauge | none | 1 when the model is loaded, 0 while it loads or if loading failed |
| `sasta_requests_total` | counter | `status` = `ok`, `error`, `cancelled`, `rejected` | requests by outcome; `rejected` is the 429s |
| `sasta_rejected_requests_total` | counter | `reason` = `queue_full` | 429s by reason; `queue_full` is the only reason the code has |
| `sasta_tokens_generated_total` | counter | none | tokens produced; its rate is tokens/sec |
| `sasta_active_requests` | gauge | none | requests decoding in the batch (requests being prefilled are not counted) |
| `sasta_waiting_requests` | gauge | none | requests in the queue |
| `sasta_max_batch` | gauge | none | batch slots (`MAX_BATCH`) |
| `sasta_queue_limit` | gauge | none | queue length at which 429 starts (`MAX_QUEUE`) |
| `sasta_ttft_seconds` | histogram | `le` | time to first token (`_bucket`, `_sum`, `_count`) |
| `sasta_inter_token_seconds` | histogram | `le` | gap between two tokens of one request, first tokens not counted |
| `sasta_prompt_tokens_prefilled_total` | counter | none | prompt tokens of finished requests that went through the model |
| `sasta_prompt_tokens_cached_total` | counter | none | prompt tokens of finished requests that the prefix cache supplied |
| `sasta_prefix_cache_hits_total` | counter | none | prefix-cache lookups that found the prefix |
| `sasta_prefix_cache_misses_total` | counter | none | lookups that did not |
| `sasta_prefix_cache_entries` | gauge | none | prefixes in the cache now |
| `sasta_prefix_cache_bytes` | gauge | none | memory the cache holds now |
| `sasta_memory_bytes` | gauge | none | MLX active memory now |

The inter-token histogram is per token, not per decode step: the loop measures the gap between a request's tokens (it already did, for `/v1/stats` and the UI), and I record that. I do not time a decode step on its own. Prompt token counters are added when a request finishes, and cancelled or failed requests are not counted.

`/metrics` needs the shared secret when `SHARED_SECRET` is set (the same check as `/v1/*`). While the model is still loading, or if loading failed, it answers 200 with only `sasta_build_info` and `sasta_model_loaded 0`. I chose that over 503 because a scraper marks a 503 target as down, so "up but still loading" and "stopped" would look the same, and `sasta_model_loaded == 0` could never be seen. The other metrics appear once the model is loaded. Chat requests still get 503 while loading.

`/v1/stats` (also behind the secret) adds per-request `rows`, `total_tokens_per_sec`, `cache_memory_gb` and `hit_rate`. `/health` gives `status`, `model_loaded`, `model`, `active`, `waiting` and `error`, needs no secret, and never waits for the GPU thread, so a poll works during a batch.

## 6. Prometheus

The scrape job is `monitoring/prometheus.yml` and the alert rules are `monitoring/alerts.yml`. They scrape `127.0.0.1:8000/metrics` every 10 s. Prometheus is one more process on the same Mac as the GPU job, so I keep the interval at 10 s and do not run it during a benchmark I care about.

If `SHARED_SECRET` is set, put the secret alone on one line in `monitoring/sasta_token` (git ignores `monitoring/*_token`) and uncomment the `authorization:` block in the job. Prometheus then sends `Authorization: Bearer <secret>`, which the server accepts.

Alerts: `SastaDown` (scrape fails), `SastaModelNotLoaded` (`sasta_model_loaded == 0` for 3 min), `SastaRejectingRequests` (any 429 in 5 min), `SastaQueueFull` (`sasta_waiting_requests >= sasta_queue_limit`), `SastaActiveButNoTokens` (requests active, no token rate for 2 min) and `SastaMemoryHigh`. The memory threshold is `8e9` bytes in `alerts.yml`; change it to what the Mac can spare. I checked the files with `promtool check config` and `promtool check rules` from the `prom/prometheus` image.

### Option A: the gateway's monitoring stack

My gateway project (the `llm-gateway` repo) has `docker-compose.monitoring.yml` with Prometheus on `127.0.0.1:9090` and Grafana on `127.0.0.1:3001`. Its `monitoring/prometheus.yml` already has an optional `sasta` job for `host.docker.internal:8000`. To use my files there:

| File from this repo | Where it goes in the gateway repo |
|---|---|
| `monitoring/grafana/dashboards/sasta.json` | `monitoring/grafana/dashboards/sasta.json` (Grafana loads that folder) |
| `monitoring/alerts.yml` | its rules live in one `alerts.yml` that the compose file mounts, so copy the `sasta` group from my `alerts.yml` into the `groups:` list there (or mount mine as a second file and add it under `rule_files:`) |
| the `sasta` job in `monitoring/prometheus.yml` | replace the gateway's `sasta` job; keep `host.docker.internal:8000` as the target. With a secret, add `authorization` with `credentials_file: /etc/prometheus/sasta_token` and mount the token file in the compose file |

Then restart Prometheus and Grafana from the gateway folder. The dashboard has a data source picker and uses whichever Prometheus data source is selected, so it needs no uid.

### Option B: Homebrew on the Mac

    brew install prometheus grafana
    prometheus --config.file="monitoring/prometheus.yml"      http://localhost:9090
    brew services start grafana                                http://localhost:3000

In Grafana add a Prometheus data source with URL `http://localhost:9090`, then Dashboards, New, Import, and upload `monitoring/grafana/dashboards/sasta.json`. Homebrew's Grafana uses port 3000 and the gateway stack uses 3001, so they do not collide, but both Prometheus instances want 9090: run only one.

With plain Docker instead, mount the folder (`-v "$PWD/monitoring:/etc/prometheus"`), change the target to `host.docker.internal:8000` and run `prom/prometheus`.

## 7. Grafana

`monitoring/grafana/dashboards/sasta.json` is the dashboard "Sasta Ollama", refreshing every 10 s over the last 30 minutes. Panels: model loaded, active, waiting and memory at the top; tokens/sec; requests/sec by status; active vs waiting vs max batch and queue limit; time to first token p50 and p95; time between tokens p50 and p95; prefix-cache hit ratio; prefix-cache size (bytes and entries); prompt tokens prefilled vs skipped; rejections per minute; memory. The time-to-first-token histogram stops at 10 s, so a quantile near 10 s means "at least that". The built-in Load page in the UI shows the live batch without Grafana and is unchanged.

## 8. What is not in the repo

- No tunnel (section 3).
- No `launchd` plist in the repo (section 2).
- No Trivy step in CI and no `.trivyignore` (section 4).
- No decode-step timing in `/metrics`, only the gap between a request's tokens. A per-step histogram would need a timer in the GPU loop, which I did not add.
- No metric for prefix-cache evictions, queue wait time or request duration; the numbers are in `/v1/stats` or the per-request stats, not exported.
- I have not left Prometheus and Grafana running for days, so no claim about their cost on this Mac.
- No log file or rotation; stdout only.
- No soak test (REQUIREMENTS.md N5), so no claim about memory growth over days.
