# Runbook

## Run it

Needs an Apple Silicon Mac, Python 3.13 and Node 24. The model (`mlx-community/Qwen2.5-3B-Instruct-4bit`, about 1.75 GB) downloads to `~/.cache/huggingface` on first start.

    make setup      venv, Python and Node packages, UI build, .env from .env.example
    make start      API and built UI on http://127.0.0.1:8000
    make dev        API on :8000 and the Vite dev server on :5173

The server answers straight away and loads the model in the background. `/health` says `"model_loaded": false` until it is ready; chat calls get 503 with `Retry-After: 5` in that time.

## Check it

    make lint       ruff
    make test       CPU tests, no model needed (what CI runs)
    make test-gpu   real-model tests: batching correctness, sanity set, openai client
    make loadtest   load test against a running server (see TESTING.md); --url takes http://host:port or http://host:port/v1
    make prefix-check   cold vs warm time to first token with a long shared system prompt

Run one GPU job at a time. Two processes each loading the model compete for the same GPU and memory, and the numbers mean nothing.

## Settings that matter

All settings come from `.env` (see `.env.example`).

| Setting | Default | What it does |
|---|---|---|
| `BATCHING` | `on` | `off` serves one request at a time (the baseline for the load test) |
| `MAX_BATCH` | 8 | most requests decoding together |
| `MAX_QUEUE` | 8 | most requests waiting; more get 429 |
| `MAX_CONTEXT_TOKENS` | 8192 | longest prompt plus answer |
| `PREFILL_CHUNK_SIZE` | 512 | prompt positions read per loop turn: requests that arrive together share one pass up to this many (rows times the longest prompt); a longer prompt is read alone in chunks of this size, and running rows wait one chunk per turn |
| `MAX_MESSAGES`, `MAX_MESSAGE_CHARS` | 64, 100000 | cheap size caps checked before tokenizing |
| `MAX_BODY_BYTES` | 1000000 | bigger bodies get 413: early from `Content-Length`, otherwise once the bytes received pass the cap |
| `SHARED_SECRET` | empty | when set, every `/v1/*` call and `/metrics` need `X-Shared-Secret` or `Authorization: Bearer` |
| `HOST`, `PORT` | 127.0.0.1, 8000 | bind address |

## Running with the gateway on this Mac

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

## Next step, not built: a tunnel

To let a gateway outside this Mac use Sasta, start a tunnel (Tailscale Funnel or Cloudflare Tunnel) to port 8000, set `SHARED_SECRET`, and give the gateway the tunnel URL and the secret. Never open a tunnel without the secret.

## When something breaks

| What you see | What to do |
|---|---|
| `/health` says `"status": "error"` | The model failed to load. The `error` field only says "model failed to load; see server log"; the reason is in the server log. Usually a wrong `MODEL_ID` or no network on the first download. Fix `.env` and restart. |
| Chat returns 503 for a long time | The model is still loading (first download) or failed; check `/health`. |
| Many 429s | The batch and queue are full. Either the client sends more than `MAX_BATCH + MAX_QUEUE` at once (requests being prefilled count toward `MAX_BATCH`), or requests are long. Raise `MAX_QUEUE` carefully, or send fewer at once. |
| Answers look like nonsense after an engine change | Run `make test-gpu`; the sanity set and same-answer tests catch padding and mask mistakes. |
| Every request in a batch fails at once | A shared decode or sampling step raised; the batch was reset on purpose (DECISIONS.md D10). The traceback is in the log next to the request ids. |
| Tokens per second much lower than TESTING.md | Something else is using the GPU or memory bandwidth (another model, a big build, a browser playing video). Check Activity Monitor. |
| The Mac slept during a request | The request fails; the server keeps running and needs no restart. |

Logs are JSON lines on stdout with `request_id` on each line. To follow one request: `make start | grep req_7f3a`.
