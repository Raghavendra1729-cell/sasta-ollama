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
| `PREFILL_CHUNK_SIZE` | 512 | prompt positions read per loop turn: requests that arrive together share one pass up to this many (rows times the longest prompt); a longer prompt is read alone in chunks of this size |
| `PREFILL_CHUNK_BUSY` | 128 | the same limit while other requests are writing, because they wait for each pass. Smaller means shorter pauses for them and a slower first token for the one joining |
| `MAX_MESSAGES`, `MAX_MESSAGE_CHARS` | 64, 100000 | cheap size caps checked before tokenizing |
| `MAX_BODY_BYTES` | 1000000 | bigger bodies get 413: early from `Content-Length`, otherwise once the bytes received pass the cap |
| `SHARED_SECRET` | empty | when set, every `/v1/*` call and `/metrics` need `X-Shared-Secret` or `Authorization: Bearer` |
| `HOST`, `PORT` | 127.0.0.1, 8000 | bind address |

## Gateway, tunnel, monitoring

See [OPERATIONS.md](OPERATIONS.md).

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
