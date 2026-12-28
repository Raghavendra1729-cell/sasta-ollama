# Sasta Ollama

A small LLM server for Apple Silicon that answers several users at once on one GPU, through the same API format as OpenAI. I wrote the serving part myself, to learn what tools like Ollama and vLLM do inside. It needs the Apple GPU, so it runs on my Mac and there is no public link.

## What I measured

Tokens per second of all users together, with the median time to first token in brackets. Each user sends 3 different questions one after another, at most 128 tokens each, median of 3 runs. MacBook Air M2, 16 GB, 15 December 2026, with `mlx-community/Qwen2.5-3B-Instruct-4bit`.

| Users | My server, batching on | My server, batching off | `mlx_lm.server`, same model file |
|---|---|---|---|
| 1 | 43.6 (228 ms) | 43.8 (228 ms) | 38.1 (249 ms) |
| 2 | 58.8 (411 ms) | 43.4 (3.1 s) | 53.6 (426 ms) |
| 4 | 96.5 (635 ms) | 43.0 (9.1 s) | 86.8 (786 ms) |
| 8 | 157.6 (1.5 s) | 30.0 (30.0 s) | 90.7 (3.1 s) |

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/chart-dark.svg">
    <img src="docs/images/chart.svg" alt="Line chart of the table: tokens per second for 1, 2, 4 and 8 users. My server with batching on: 43.6, 58.8, 96.5 and 157.6. With batching off: 43.8, 43.4, 43.0 and 30.0. mlx_lm.server: 38.1, 53.6, 86.8 and 90.7. The last two lines are dashed after 4 users, because the Mac had probably slowed down by then.">
  </picture>
</p>

- **Batching gives 3.7 times the total speed** of one request at a time, 157.6 against 43.0. That is the batching-off number at 4 users. I do not use the 30.0 at 8 users, because by then the Mac had slowed down: with batching off, the gap between two tokens grew from 21 to 30 ms for the same work.
- **At 1 to 4 users my server is 10 to 14% faster than `mlx_lm.server`.** The Mac was probably slower during its 8-user run too, so I do not count on that row.
- **A repeated system prompt is read once.** With a prompt of 806 tokens, the first token came after 117 ms instead of 2,397 ms.
- **Shorter stops when somebody joins.** With 8 users the longest stop in a stream went from 1.7 and 2.0 s to 0.5 and 0.6 s after two changes: new prompts are read in smaller pieces, and MLX keeps less freed memory. In return, somebody who joins with a long prompt waits about 6% longer, and when 8 long prompts arrive at once, the tokens of the running answers come more slowly. The table is from before these changes. The total speed stayed about the same.

The numbers move with what else the Mac is doing: on 27 December, with other apps open, 8 users got 126 and 128 tokens per second. The method, the result files and more scenarios are in [docs/TESTING.md](docs/TESTING.md).

## How it works

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-dark.svg">
    <img src="docs/images/architecture.svg" alt="How Sasta Ollama answers one request. A client, my UI or any OpenAI client, sends it to one FastAPI process. 1, Check: bad requests stop here. 2, Queue: at most 8 requests wait, the next one gets a 429. Then one GPU thread, which owns the model, repeats one loop. 3, Admit: a request gets in when one of 8 rows is free. 4, Prefill: it reads the prompt, in pieces if it is long, and reuses saved system prompts from the prefix cache. 5, Decode: it writes one token for every running answer, from a batch KV cache with one row per request. The tokens go through one queue per request and reach the client as server-sent events.">
  </picture>
</p>

The thick blue line is one request through my server and back, and the thin one is the loop that the GPU thread repeats for every token. A bad request, a full queue or a model that is still loading gets its error before any GPU work. A long prompt is read in pieces with a decode step in between, so the others keep writing. A request can join or leave the batch while the others are in the middle of their answers.

The model code and the tokenizer come from mlx-lm. The loop, the batch KV cache, the prefix cache, the sampling and the API are mine. [docs/DESIGN.md](docs/DESIGN.md) follows one request through the code and says what happens when a part fails.

## Run it

You need an Apple Silicon Mac, Python 3.13 and Node 24. The first start downloads the model (about 1.75 GB).

```sh
make setup    # creates .env and .venv, installs the packages, builds the UI
make start    # API and UI on http://127.0.0.1:8000
```

Open http://127.0.0.1:8000 and send a prompt, then click a word of the answer to see the five tokens the model weighed. On the Load page, start 4 users and watch their requests join and leave the running batch. Or send a request:

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"In one sentence, what is a KV cache?"}],"max_tokens":60,"temperature":0}'
```

The `openai` Python client works too, with only the base URL changed. `tools`, JSON mode and some other fields that I do not support get a 400 that names the field ([docs/API.md](docs/API.md#other-fields) has the list). `make monitoring-up` starts Prometheus and a Grafana dashboard in Docker ([docs/OPERATIONS.md](docs/OPERATIONS.md#prometheus-and-grafana)).

## Tests

```sh
make lint        # ruff
make test        # the engine and the API on a fake model, no GPU
make test-gpu    # the real model; stop the server first
cd frontend && npm test
```

The most important tests check that a request gives the same tokens alone, in a batch, joining midway and next to a cancelled one. CI runs everything except the real-model tests on each push to `main` and each pull request, plus the UI build and dependency audits.

## Docs

| File | What is in it |
|---|---|
| [Design](docs/DESIGN.md) | one request, the running batch, the loop, the caches, failures |
| [Decisions](docs/DECISIONS.md) | each choice, what I did not pick, and why |
| [Testing](docs/TESTING.md) | the tests, the load test method and all results |
| [Incidents](docs/INCIDENTS.md) | what went wrong and what I changed |
| [Operations](docs/OPERATIONS.md) | settings, connecting my gateway, metrics, logs, what to do when it breaks |
| [API](docs/API.md) | every field and error |
| [Requirements](docs/REQUIREMENTS.md) | what I set out to build |
| [UI](frontend/README.md) | the pages |
