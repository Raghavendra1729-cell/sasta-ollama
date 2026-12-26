# Sasta Ollama

A small LLM inference server for Apple Silicon. I wrote it to see how one GPU can serve several users at once, and what tools like Ollama and vLLM do inside.

- **Eight users at once.** 157.6 tokens/sec in total for 8 users, against 43.6 for one, on a MacBook Air M2.
- **My own serving engine.** Continuous batching (requests join and leave a running batch), a batch KV cache, a prefix cache for repeated system prompts, and the prefill and decode loop. The model code is mlx-lm's.
- **Works with the `openai` client.** Change the base URL and nothing else.
- **You can watch it work.** The UI shows every token's alternatives and every batch slot live.

It runs `mlx-community/Qwen2.5-3B-Instruct-4bit` through MLX. It is local only: it needs the Apple GPU, so it is not hosted anywhere.

![The Playground after a reply](docs/images/playground.png)

*The Playground after a real reply. On the right, each decode step with the five tokens the model weighed.*

## Run it

You need an Apple Silicon Mac, Python 3.13 and Node 24. The first start downloads the model (about 1.75 GB).

    make setup    # creates .env and .venv, installs the packages, builds the UI
    make start    # API and UI on http://127.0.0.1:8000

Open http://127.0.0.1:8000. The page says "Loading model" until it is ready. Or send a request:

    curl -s http://127.0.0.1:8000/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d '{"messages":[{"role":"user","content":"In one sentence, what is a KV cache?"}],"max_tokens":60,"temperature":0}'

Settings are in `.env` ([docs/RUNBOOK.md](docs/RUNBOOK.md) explains the ones that matter). Every field and error, and the Python client, is in [docs/API.md](docs/API.md).

## Results

Total tokens/sec, with the median time to first token in brackets. Each user sends 3 different questions one after another, 128 tokens max, median of 3 runs.

| users | batching on | batching off | `mlx_lm.server` |
|---|---|---|---|
| 1 | 43.6 (228 ms) | 43.8 (228 ms) | 38.1 (249 ms) |
| 2 | 58.8 (411 ms) | 43.4 (3.1 s) | 53.6 (426 ms) |
| 4 | 96.5 (635 ms) | 43.0 (9.1 s) | 86.8 (786 ms) |
| 8 | **157.6 (1.5 s)** | 30.0 (30.0 s) | 90.7 (3.1 s) |

MacBook Air M2, 16 GB, on AC power, 15 December 2026. Speed changes with what else the Mac is doing: on 27 December, with other apps open, 8 users got 126 and 128. Files: [on](bench/results/sasta-batching-on-distinct-20261215-051416.json), [off](bench/results/sasta-batching-off-distinct-20261215-052446.json), [mlx_lm.server](bench/results/mlx-lm-server-distinct-20261215-054519.json).

- **Batching** gives 3.7x the total speed of one request at a time (157.6 against 43.0, the batching-off figure at 4 users). At 8 users batching off fell to 30.0 and I do not know why, so I do not use the bigger ratio.
- **Prefix cache.** With a long shared system prompt, the first token came after 117 ms instead of 2397 ms ([file](bench/results/prefix-check-20261215-053950.json)).
- **Shorter stops when someone joins.** After those runs I made the server read a new prompt in smaller pieces while others are writing. The longest stop at 8 users went from 1738 and 2048 ms to 528 and 563 ms, at about the same total speed. With one user writing and a second one sending about 1,200 tokens, it went from 1385 to 376 ms, and the second user's first token came about 6% later ([before and after](docs/TESTING.md#4-before-and-after-two-engine-changes)).

**Where it is weaker.** `mlx_lm.server` pauses running requests less at 2 and 4 users (71 and 86 ms, against 237 and 793 ms for mine in the table's runs; mine is about 500 ms at 4 users after the change). Long prompts are slow: with 8 prompts of about 2,300 tokens at once, the last user waits about a minute. `mlx_lm.server` also refused 1 or 2 of 24 connections in some 8-user runs, which are left out of its numbers.

How I measured, the shared-system and long-prompt runs, the spread between runs and what I could not explain are in [docs/TESTING.md](docs/TESTING.md).

![The Load page after four users finished twelve requests](docs/images/load-view.png)

*The Load page after one user ran 3 requests: orange is reading the prompt, blue is writing tokens.*

## Watch it in Grafana

    make monitoring-up      # needs Docker; dashboard on http://127.0.0.1:3005
    make monitoring-down

The dashboard shows speed, the queue, time to first token, pauses, memory and the prefix cache. Each request also leaves log lines with its id, times and token counts, never its text. Details are in [docs/OPERATIONS.md](docs/OPERATIONS.md).

## How it works

A request goes through the route (`backend/app/api/chat.py`), which answers 400, 404, 413 or 429 before any GPU work. The prompt is tokenized in a worker thread. One GPU thread then runs a single loop: admit waiting requests, read (prefill) their prompts, and take one decode step for every row of the batch. A long prompt is read in chunks with a decode step in between, so the others keep writing. Tokens go back to the client as JSON or SSE.

- [Design](docs/DESIGN.md): the loop, the batch cache layout, the prefix cache, failure handling.
- [Decisions](docs/DECISIONS.md): each choice, what I did not pick, and why.
- [Incidents](docs/INCIDENTS.md): what went wrong and what I changed.
- [Testing](docs/TESTING.md): the tests, the load test method and all results.
- [Requirements](docs/REQUIREMENTS.md), [API](docs/API.md), [Runbook](docs/RUNBOOK.md), [Running and monitoring](docs/OPERATIONS.md).

## Where things are

    backend/app/api/        HTTP only: routes, request checks, SSE, body-size and request-id middleware, shared secret
    backend/app/services/   the engine: scheduler loop, batch KV cache, prefill, sampler, stop strings, prefix cache, metrics
    backend/app/schemas/    the request model and the OpenAI fields I refuse
    backend/tests/          CPU tests on a fake model; tests/gpu/ needs the real model
    frontend/               React + TypeScript UI (Playground, Load, Checks)
    scripts/                load test, join-pause check, prefix-cache check, tokenizer thread check
    bench/                  the questions and the result files behind every number here
    monitoring/             Prometheus and Grafana in Docker: scrape config, alerts, dashboard
    docs/                   design, decisions, requirements, testing, API, runbook, operations, incidents

## Tests

    make lint        # ruff
    make test        # CPU tests on a fake model, no weights needed (what CI runs)
    make test-gpu    # real-model tests; stop the server first, two processes would share the GPU
    cd frontend && npm test && npm run build

The CPU tests check that a request gives exactly the same tokens alone, in a batch, joining mid-way and next to a cancelled one.

## What is not done

- No long soak run, so I have not checked hours of use for errors or memory growth.
- First come, first served: a long answer holds its batch slot until it ends.
- One model, one Mac.
- `tools`, `response_format`, `logprobs`, `n > 1` and similar fields are not implemented. They get a 400 that names the field.
- The UI has unit and component tests but no automated browser test.
