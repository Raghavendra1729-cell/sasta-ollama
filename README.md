# Sasta Ollama

A small LLM inference server for Apple Silicon. I wrote it to see how one GPU can serve several users at once, and what tools like Ollama and vLLM do inside.

It runs `mlx-community/Qwen2.5-3B-Instruct-4bit` through MLX and speaks the OpenAI chat completions format, so the official `openai` client works by changing the base URL. The model code is mlx-lm's; the serving part is mine: the prefill and decode loop, a batch KV cache, a prefix cache for repeated system prompts, and continuous batching (requests join and leave a running batch while it decodes).

![The Playground after a reply](docs/images/playground.png)

*The Playground just after a real reply: the output on the left, and on the right each decode step with the five candidate tokens the model weighed and how long the step took. It is a single request with alternatives shown.*

## Run it

An Apple Silicon Mac, Python 3.13 and Node 24. I use an M2 MacBook Air with 16 GB. The first start downloads the model (about 1.75 GB) to `~/.cache/huggingface`.

    make setup    # creates .env and .venv, installs the packages, builds the UI
    make start    # API and UI on http://127.0.0.1:8000
    curl -s http://127.0.0.1:8000/health    # chat calls get a 503 until this says "model_loaded":true

The server answers right away and loads the model in the background. Then open http://127.0.0.1:8000 for the UI, or send one request from a second terminal:

    curl -s http://127.0.0.1:8000/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d '{"messages":[{"role":"user","content":"In one sentence, what is a KV cache?"}],"max_tokens":60,"temperature":0}'

The answer is the 3B model's and not a good one; the point is the shape. Settings are in `.env`; `.env.example` has every one, and [docs/RUNBOOK.md](docs/RUNBOOK.md) explains the ones that matter. Every field and error, and the same request with the `openai` Python client, is in [docs/API.md](docs/API.md). A request with a field I do not implement, like `tools`, gets a 400 that names the field instead of being ignored.

## What the UI shows

Three pages: Playground (click a word to see the other tokens the model considered), Load (the batch live, plus the measured results) and Checks (small live checks against the running server). More in [frontend/README.md](frontend/README.md).

![The Load view after one user finished three requests](docs/images/load-view.png)

*The Load view after one user ran 3 requests from the browser: each bar is one request in its slot, first reading the prompt (orange), then writing tokens (blue), ending in "N+ tok".*

![The measured results panel](docs/images/measured.png)

*The "Measured on this Mac" panel. It reads the files in `bench/results/` when the UI is built, so the bars are the numbers in the first table below.*

![A recorded 8-user run played back](docs/images/recorded-run.png)

*A recorded run with batching off and 8 users played back, marked "Not live": one slot, seven requests waiting.*

![The Playground on a phone](docs/images/phone.png)

*The same Playground at 390 px wide.*

## Measured results

MacBook Air M2 (16 GB), on AC power, nothing else running, 15 December 2026. Closed loop: each user sends 3 streamed requests one after another, 128 max tokens, temperature 0, median of 3 runs (the min and max are in the files). Every request is a different question from `bench/questions.txt`, so no server can answer from a cache of a repeated prompt. `mlx_lm.server` 0.32.2 ran with `--prompt-cache-size 0` in the first scenario. Method details are in [docs/TESTING.md](docs/TESTING.md).

Scenario `distinct`, total tokens/sec, with the median time to first token (TTFT) in ms in brackets:

| users | Sasta, batching on | Sasta, batching off | `mlx_lm.server` |
|---|---|---|---|
| 1 | 43.6 (228) | 43.8 (228) | 38.1 (249) |
| 2 | 58.8 (411) | 43.4 (3149) | 53.6 (426) |
| 4 | 96.5 (635) | 43.0 (9081) | 86.8 (786) |
| 8 | 157.6 (1495) | 30.0 (29982) | 90.7 (3101) |

Files: [on](bench/results/sasta-batching-on-distinct-20261215-051416.json), [off](bench/results/sasta-batching-off-distinct-20261215-052446.json), [mlx_lm.server](bench/results/mlx-lm-server-distinct-20261215-054519.json).

Scenario `shared-system` (the same 200-token system prompt in front of every question; `mlx_lm.server` with its default prompt cache), batching on against `mlx_lm.server`:

| users | Sasta tok/s (TTFT p50 ms) | `mlx_lm.server` tok/s (TTFT p50 ms) |
|---|---|---|
| 1 | 39.8 (147) | 36.0 (173) |
| 2 | 46.8 (275) | 42.3 (402) |
| 4 | 68.7 (304) | 60.0 (385) |
| 8 | 113.8 (323) | 99.6 (570) |

Files: [Sasta](bench/results/sasta-batching-on-shared-system-20261215-053152.json), [mlx_lm.server](bench/results/mlx-lm-server-shared-system-20261215-054836.json).

What these files show:

- **Batching.** At 8 users, batching on gives 157.6 tok/s against 30.0 with it off (5.3x). The off run was at 43.0 with 4 users, so 3.7x against that is the fairer ratio. I do not know why the off run fell at 8 users (its three runs are 22.7, 30.0 and 30.1) and I did not measure temperature. The median time to first token at 8 users is 30.0 s with batching off and 1.5 s with it on. Per-request speed drops as the batch grows: 46.9 tok/s for one user, 25.2 per request at 8 users (batching on, `distinct` file).
- **Where this server is ahead of `mlx_lm.server`.** Total tokens/sec is higher at every user count in the `distinct` and `shared-system` scenarios (1.7x at 8 users in `distinct`, 1.14x in `shared-system`). Median time to first token is lower at every user count too, by only 21 and 15 ms at 1 and 2 users in `distinct`. At 8 users in `distinct` the longest pause between two streamed chunks was 1357 ms against 2857 ms.
- **Where `mlx_lm.server` is ahead.** The longest pause between chunks at 2 and 4 users in `distinct`: 71 and 86 ms against my 237 and 793 ms. Most likely a request joining my batch pauses the running ones while its prompt is read; I did not isolate it. At 1 user in `distinct` its longest pause is 27 ms against my 31, and at 2 and 4 users in `shared-system` the pauses are about even (298 against 316, 320 against 327). At 8 users in `shared-system` I am ahead (516 ms against its 648). Total tokens/sec and median time to first token are better on my side everywhere in `distinct` and `shared-system` (not in `long-burst`, below).
- **`mlx_lm.server` at 8 users.** It returned `ConnectError` for 1 or 2 of the 24 requests in 4 of its 6 runs at 8 users (the `shared-system` row above is 22 of 24 ok), and my server had no errors in any run. Those requests are left out of its numbers. I do not know the cause.
- **Long prompts are slow.** The `long-burst` scenario sends 5, then 8, prompts of about 2,300 tokens at once with 64 max tokens, medians of 3 runs. Files: [mine](bench/results/sasta-batching-on-long-burst-20261215-053859.json), [mlx_lm.server](bench/results/mlx-lm-server-long-burst-20261215-084206.json), run with `--prompt-cache-size 0`. I measured these numbers before I fixed the script, and the comparison was not fair to `mlx_lm.server`. The old `scripts/loadtest.py` put the system prompt (204 tokens with its chat template markers) in front of every `long-burst` prompt and its warm-up request left that prefix in my server's cache, while `mlx_lm.server` ran with `--prompt-cache-size 0`, so my server got a cached system prompt the other server did not get. Computed from token counts, not measured: with the chat template the prompts were 2,599 to 2,682 tokens, so my server could skip at most 204 of them per request, 7.6% to 7.8% of the prompt; the files do not record cache hits and I did not measure what that is worth in time. The script now sends the system prompt only in `shared-system`, so these two files cannot be reproduced with it, and I have not rerun the comparison with the fixed script. Longest time to first token: mine 34.6 s and 85.3 s, `mlx_lm.server` 37.6 s and 54.1 s. Total tokens/sec: mine 7.8 and 5.4, `mlx_lm.server` 7.3 and 6.5. Median time to first token: mine 20.5 s and 44.2 s, `mlx_lm.server` 37.6 s and 54.1 s. Longest pause between two streamed chunks: mine 1480 ms and 2570 ms, `mlx_lm.server` 74 ms and 92 ms. At 5 users total tokens/sec is about even; at 8 users `mlx_lm.server` is ahead on total tokens/sec, on the longest wait and on pauses. My medians for time to first token are lower, but that is where a skipped prefix helps me, so with the caveat above the long-prompt result is not a clear win either way. The two files were measured about three hours apart, and `mlx_lm.server` had `ConnectError` on 3 of 24 requests at 8 users (2 of 8 in the median run its 8-user numbers come from). Mine had one 8-user run with a pause of 7.1 s; I do not know why. The full comparison, with the ranges of the 3 runs, is in [docs/TESTING.md](docs/TESTING.md).
- **Prefix cache.** With a long shared system prompt (806 prompt tokens in total), time to first token was 2396.6 ms cold and a median of 117.0 ms warm (4 warm requests, identical answers) ([file](bench/results/prefix-check-20261215-053950.json)).
- **Memory.** The most active memory sampled from `/v1/stats` was, over all individual runs of my server, 1.77 to 2.33 GB in the `distinct` and `shared-system` files and 2.76 to 3.08 GB in `long-burst`. `mlx_lm.server` has no memory figure because the stats endpoint is mine.

## What is not done

- No soak run with the current method, so I have not checked a long run for errors or memory growth.
- The `long-burst` comparison was measured with the old script, which gave my server a cached system prompt, and I have not rerun it with the fixed one. It is also one session per server, 3 runs each, about three hours apart, and I do not know why `mlx_lm.server` refused connections at 8 users there.
- First come, first served: a long answer holds its batch slot until it ends, and a long prompt pauses the running requests while it is read.
- One model, one Mac, not hosted anywhere. There is no tunnel for a gateway outside this Mac (the idea is in [docs/OPERATIONS.md](docs/OPERATIONS.md)).
- `tools`, `response_format`, `logprobs`, `n > 1` and similar fields are not implemented (400).
- The UI has unit and component tests but no automated browser test. The screenshots above are from the UI served by the running server.

## Where things are

    backend/app/api/        HTTP only: routes, request checks, SSE, body-size and request-id middleware, shared secret
    backend/app/services/   the engine: scheduler loop, batch KV cache, prefill, sampler, stop strings, prefix cache, metrics
    backend/app/schemas/    the request model and the OpenAI fields I refuse
    backend/app/            main.py (app and server), config.py (settings), errors.py (OpenAI error shape)
    backend/tests/          CPU tests on a fake model; tests/gpu/ needs the real model
    frontend/               React + TypeScript UI (Playground, Load, Checks)
    scripts/                load test, prefix-cache check, tokenizer thread check
    bench/                  the questions and the result files behind every number here
    monitoring/             Prometheus scrape config, alert rules, Grafana dashboard
    docs/                   design, decisions, requirements, testing, API, runbook, operations, incidents

## How it works

A request goes through the route (`backend/app/api/chat.py`), which answers 400, 404, 413 or 429 before any GPU work. The prompt is tokenized in a worker thread. One GPU thread then runs a single loop: admit waiting requests, prefill them, and take one decode step for every row of the batch. Tokens go back to the client as JSON or SSE.

- [Design](docs/DESIGN.md): the loop, the batch cache layout, the prefix cache, failure handling.
- [Decisions](docs/DECISIONS.md): each choice, what I did not pick, and why.
- [Requirements](docs/REQUIREMENTS.md): what I set out to build and how each point is checked.
- [Testing](docs/TESTING.md): the tests and the load test method.
- [API](docs/API.md) and [Runbook](docs/RUNBOOK.md): fields, settings, and what to do when something breaks.
- [Running and monitoring](docs/OPERATIONS.md): how it runs on this Mac, behind my gateway, the tunnel idea, Trivy, and the Prometheus and Grafana files in `monitoring/`.
- [Incidents](docs/INCIDENTS.md): what went wrong and what I changed.

## Tests

    make lint        # ruff
    make test        # CPU tests on a fake model, no weights needed (what CI runs)
    make test-gpu    # real-model tests; stop the server first, two processes would share the GPU
    cd frontend && npm test && npm run build
