# Sasta Ollama

A small LLM server for Apple Silicon that answers several users at once on one GPU, through the same API format as OpenAI. I wrote the serving part myself, to learn what tools like Ollama and vLLM do inside.

**[Open the recorded demo](https://raghavendra1729-cell.github.io/sasta-ollama/)**, which plays two real runs from my MacBook. No model is running there, because the server needs the GPU of an Apple Silicon Mac. If you have one, you can [run it yourself](#run-it).

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/side-by-side-dark.gif">
    <img width="830" src="docs/images/side-by-side.gif" alt="Two recorded runs on the same clock. With batching on, 8 users ask 24 questions in 8 lanes side by side and everybody is served after 19.6 seconds, at 150.5 tokens per second. With batching off, one lane works through the same questions one after another. That takes 70.7 seconds, at 41.7 tokens per second.">
  </picture>
</p>

The same 8 users with batching on and with batching off, recorded on 29 December 2026 and played 10 times faster here. I recorded them apart from the load test, so their numbers differ a little from the table below. Each bar is one answer, and in the short gaps between them the server was reading the next prompt. With batching, one step of the GPU writes the next token of every running answer.

## What I measured

Tokens per second of all users together, with the median time to first token in brackets. Each user sends 3 different questions one after another, at most 128 tokens each. MacBook Air M2, 16 GB, 29 December 2026, with `mlx-community/Qwen2.5-3B-Instruct-4bit`. The three servers took turns, and every run started on a cool Mac. Each case ran 3 times, and the table shows the run with the middle speed.

| Users | My server, batching on | My server, batching off | `mlx_lm.server`, same model file |
|---|---|---|---|
| 1 | 40.8 (237 ms) | 41.9 (229 ms) | 37.4 (253 ms) |
| 2 | 58.5 (401 ms) | 42.5 (3.2 s) | 50.9 (438 ms) |
| 4 | 95.3 (610 ms) | 42.0 (9.3 s) | 86.9 (774 ms) |
| 8 | 156.6 (867 ms) | 40.8 (21.1 s) | 130.2 (1.4 s) |

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/chart-dark.svg">
    <img src="docs/images/chart.svg" alt="Line chart of the table: tokens per second for 1, 2, 4 and 8 users. My server with batching on: 40.8, 58.5, 95.3 and 156.6. With batching off: 41.9, 42.5, 42.0 and 40.8. mlx_lm.server: 37.4, 50.9, 86.9 and 130.2.">
  </picture>
</p>

- **Batching gives 3.7 times the total speed** of one request at a time: 156.6 against 42.5, the best number with batching off. It is not 8 times, because one step for 8 answers takes longer than a step for one (37.5 ms against 22.1 ms), and new prompts are read in between.
- **My server is 9 to 15% faster than `mlx_lm.server`**, the server that comes with mlx-lm, with 1 to 4 users. With 8 users the table shows 20%, but a part of that is not speed: in each run `mlx_lm.server` refused 1 or 2 of the 24 requests, so its batch was not full to the end. The median time between two tokens was 37.5 ms on mine and 42.7 ms there, which is 14%. Both use the same model code, and I have not measured where the difference comes from.
- **My test of 15 December was not fair to `mlx_lm.server`.** With 8 users it got only 90.7, and my server got 157.6. It ran last, probably on a warm Mac, so I measured again in turns.
- **41 of 48 answers are the same, token for token**, with 8 users at once and with one request at a time (temperature 0). The other 7 part where the two tokens were almost equally likely, less than 1 percentage point apart. A second run gave 42, because which requests share a batch depends on timing.
- **A repeated system prompt is read once.** With a prompt of 806 tokens, the first token came after 117 ms instead of 2,397 ms (15 December).
- **Shorter stops when somebody joins.** With 8 users the longest stop in a stream went from 1.7 and 2.0 s to 0.5 and 0.6 s (two runs each, 27 December), after I made the server read new prompts in smaller pieces and keep less freed memory. In return, somebody who joins with a long prompt waits about 6% longer.

The method, both load tests and all result files are in [docs/TESTING.md](docs/TESTING.md).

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
  -d '{"messages":[{"role":"user","content":"In one sentence, what is a load balancer?"}],"max_tokens":60,"temperature":0}'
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
