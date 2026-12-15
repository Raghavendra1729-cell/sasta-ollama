# Deploy and monitor

This is how Sasta Ollama is "deployed" and watched. There is no cloud deployment. It runs on my Mac. Anything below marked "not in the repo yet" is something I have not built; the steps or snippet are there so it can be added.

## 1. Where this runs and why

It runs on an Apple Silicon Mac only. The model runs on MLX, which needs the Apple GPU. That rules out Docker (a Linux container on a Mac cannot reach the Apple GPU) and a cloud VM (no Apple GPU there). So there is no Dockerfile and no container image in this repo.

For a demo this means the server is on my laptop. If the Mac is asleep, off or busy, the demo is down or slow. A hosted gateway cannot reach it unless I open a tunnel (section 3). The Mac sleeping during a request fails that request; the server keeps running (RUNBOOK.md).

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

## 2. Keeping it running on the Mac

Start it by hand:

    make setup      once: venv, packages, UI build, .env
    make start      API and built UI on http://127.0.0.1:8000

`make start` builds the UI first if `frontend/dist/index.html` is missing. After a UI change, rebuild with `make ui-build` (`npm ci && npm run build` in `frontend/`) and restart. The server serves the built UI at `/`.

Logs are JSON lines on stdout, one `request_id` per line, level from `LOG_LEVEL`. The server writes no log file of its own. With `make start` they land in the terminal; to keep them, redirect stdout (see the plist below).

On shutdown (Ctrl+C or SIGTERM) the GPU loop stops at once and does not wait for open requests. Requests that are waiting or running get an error event with code `shutting_down`; a non-stream request gets 503; new requests are refused with 503 (DESIGN.md).

Memory: I have no measured figure for the process. DECISIONS.md D7 gives a worst case computed from the settings, not measured: about 2.4 GB of KV cache at the default `MAX_BATCH` and `MAX_CONTEXT_TOKENS`, on top of the 1.75 GB model. `sasta_memory_bytes` and `memory_gb` in `/v1/stats` show the real value.

### Start at login with launchd (not in the repo yet)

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

Not built: a tunnel. To let a gateway outside this Mac use Sasta, start a tunnel (Tailscale Funnel or Cloudflare Tunnel) to port 8000, set `SHARED_SECRET`, and give the gateway the tunnel URL and the secret. Never open a tunnel without the secret.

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

CI (`.github/workflows/ci.yml`) has no Trivy step. It already runs `pip-audit` on the Python dependencies and `npm audit --audit-level=high` in `frontend/`. Trivy is not in the repo yet. To add it, put this job under `jobs:` in the workflow:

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

For a finding, I bump the dependency first. If I cannot, I add the ID to `.trivyignore` (not in the repo yet; create it at the repo root) with a reason and a date, one ID per line:

    # 2026-12-15: used only in tests, no fix released yet. Look again by 2027-01-15.
    CVE-0000-00000

## 5. Metrics endpoint

`GET /metrics` returns Prometheus text from `backend/app/services/prometheus.py`:

| Name | Type | Labels | Tells you |
|---|---|---|---|
| `sasta_requests_total` | counter | `status` = `ok`, `error`, `cancelled`, `rejected` | requests by outcome; `rejected` is the 429s |
| `sasta_tokens_generated_total` | counter | none | tokens produced; its rate is tokens/sec |
| `sasta_active_requests` | gauge | none | requests in the batch (decoding or prefilling) |
| `sasta_waiting_requests` | gauge | none | requests in the queue |
| `sasta_ttft_seconds` | histogram | `le` | time to first token (`_bucket`, `_sum`, `_count`) |
| `sasta_memory_bytes` | gauge | none | MLX active memory now |

`/metrics` needs the shared secret when `SHARED_SECRET` is set (it uses the same check as `/v1/*`). While the model is still loading it answers 503, like chat.

`/v1/stats` (also behind the secret) adds what `/metrics` lacks: `max_batch`, `max_queue`, per-request `rows`, `total_tokens_per_sec`, `cache_memory_gb`, and the `prefix_cache` block with `hits`, `misses` and `hit_rate`. `/health` gives `status`, `model_loaded`, `model`, `active`, `waiting` and `error`, needs no secret, and never waits for the GPU thread, so a poll works during a batch.

## 6. Prometheus

Scrape job (`prometheus.yml`). Not in the repo yet. Leave out `authorization` if `SHARED_SECRET` is empty:

    global:
      scrape_interval: 10s
    rule_files:
      - sasta-alerts.yml
    scrape_configs:
      - job_name: sasta
        metrics_path: /metrics
        scrape_interval: 10s
        scrape_timeout: 5s
        authorization:
          type: Bearer
          credentials: "<SHARED_SECRET>"
        static_configs:
          - targets: ["127.0.0.1:8000"]

Run it on the Mac with Homebrew: `brew install prometheus`, then `prometheus --config.file=prometheus.yml` (UI on http://localhost:9090). Or with Docker, where the target changes to `host.docker.internal:8000` (loopback binding is enough, see section 1):

    docker run -p 9090:9090 \
      -v "$PWD/prometheus.yml:/etc/prometheus/prometheus.yml" \
      -v "$PWD/sasta-alerts.yml:/etc/prometheus/sasta-alerts.yml" \
      prom/prometheus

Prometheus is one more process on the same Mac as the GPU job, so keep the interval at 10 s and do not run it during a benchmark you care about.

Alert rules (`sasta-alerts.yml`, not in the repo yet). I use the 8 for `MAX_BATCH`'s default; change it if `.env` differs.

    groups:
      - name: sasta
        rules:
          - alert: SastaRejectingRequests
            expr: increase(sasta_requests_total{status="rejected"}[5m]) > 0
            for: 1m
            # batch and queue are full; clients are getting 429
          - alert: SastaQueueStuckFull
            expr: sasta_waiting_requests >= 8
            for: 2m
            # waiting stays at MAX_QUEUE, so 429s are next
          - alert: SastaActiveButNoTokens
            expr: sasta_active_requests > 0 and rate(sasta_tokens_generated_total[2m]) == 0
            for: 2m
            # requests are in the batch but nothing is being generated: GPU loop stuck
          - alert: SastaDown
            expr: up{job="sasta"} == 0
            for: 1m
            # no scrape: stopped, still loading the model (503), or the secret is wrong

There is no `model_loaded` metric. `/health` has it, and `up == 0` is the closest thing in Prometheus. Adding a gauge for it is in section 8.

## 7. Grafana

No dashboard JSON ships in the repo. The built-in Load page in the UI already shows the live batch (slots, rows, tokens/sec, memory) without Grafana.

Add a data source: type Prometheus, URL `http://localhost:9090` (or `http://host.docker.internal:9090` if Grafana is in Docker). Panels:

| Panel | PromQL |
|---|---|
| Tokens/sec | `rate(sasta_tokens_generated_total[1m])` |
| Active slots vs max batch | `sasta_active_requests` and a second query `vector(8)` (8 is the default `MAX_BATCH`) |
| Queue depth | `sasta_waiting_requests` |
| Requests by outcome per minute | `sum by (status) (increase(sasta_requests_total[1m]))` |
| Median time to first token | `histogram_quantile(0.5, sum by (le) (rate(sasta_ttft_seconds_bucket[5m])))` |
| Memory | `sasta_memory_bytes` |

Prefix-cache hits vs misses is not a panel yet: those counts are only in `/v1/stats` JSON (`prefix_cache.hits`, `prefix_cache.misses`), not in `/metrics`. See section 8.

## 8. What is not built yet

- No tunnel (section 3).
- No `launchd` plist in the repo (section 2).
- No Trivy step in CI and no `.trivyignore` (section 4).
- No Prometheus config or alert rules in the repo (section 6) and no Grafana dashboard (section 7).
- No prefix-cache counters or `model_loaded` in `/metrics`. To add them, extend `render_metrics` in `backend/app/services/prometheus.py` with lines like `# TYPE sasta_prefix_cache_hits_total counter`, `sasta_prefix_cache_hits_total <n>`, the same for misses, and `# TYPE sasta_model_loaded gauge`. The prefix numbers come from `scheduler.engine.prefix_cache.stats()`; `model_loaded` would need `/metrics` to work while the model loads, which it does not now.
- No log file or rotation; stdout only.
- No soak test (REQUIREMENTS.md N5), so no claim about memory growth over days.
