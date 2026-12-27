# Sasta Ollama

A small LLM server for Apple Silicon that answers several users at once on one GPU, through the same API format as OpenAI. I wrote the serving part myself, to learn what tools like Ollama and vLLM do inside.

It runs `mlx-community/Qwen2.5-3B-Instruct-4bit` with MLX. It needs the Apple GPU, so it runs only on my Mac and there is no public link. Two things to try after [starting it](#run-it):

- **Playground.** Send a prompt, then click a word of the answer to see the five tokens the model weighed at that step.
- **Load.** Start 4 users and watch their requests join and leave the running batch.

![The Playground after a reply: the answer on the left, each step with its five candidate tokens on the right](docs/images/playground.png)

## What I measured

Total tokens per second, with the median time to first token in brackets. Each user sends 3 different questions one after another, at most 128 tokens each, median of 3 runs. MacBook Air M2, 16 GB, 15 December 2026.

| Users | My server, batching on | My server, batching off | `mlx_lm.server`, same model file |
|---|---|---|---|
| 1 | 43.6 (228 ms) | 43.8 (228 ms) | 38.1 (249 ms) |
| 2 | 58.8 (411 ms) | 43.4 (3.1 s) | 53.6 (426 ms) |
| 4 | 96.5 (635 ms) | 43.0 (9.1 s) | 86.8 (786 ms) |
| 8 | **157.6 (1.5 s)** | 30.0 (30.0 s) | 90.7 (3.1 s) |

- **Batching gives 3.7 times the total speed** of one request at a time (157.6 against 43.0, the batching-off number at 4 users). I compare with that number and not with the 30.0 at 8 users, because by then the Mac had slowed down: with batching off, the gap between two tokens grew from 21 to 30 ms for the same work.
- **A repeated system prompt is read once.** With a prompt of 806 tokens, the first token came after 117 ms instead of 2,397 ms.
- **Shorter stops when somebody joins.** With 8 users the longest stop in a stream was 1.7 and 2.0 s in two runs, and 0.5 and 0.6 s after I made the server read new prompts in smaller pieces. In return, somebody who joins with a long prompt waits about 6% longer. The table above is from before this change; in the same before and after runs the total speed stayed about the same.

The numbers move with what else the Mac is doing: on 27 December, with other apps open, 8 users got 126 and 128 tokens per second. The method, the result files and more scenarios are in [docs/TESTING.md](docs/TESTING.md).

## How it works

```mermaid
flowchart TB
    C["Client: UI, openai<br/>client or gateway"] -->|"POST /v1/chat/completions"| R["FastAPI route<br/>checks the request"]
    R -->|"JSON, SSE stream or error"| C
    R -->|"tokens of the prompt"| Q[("Waiting queue<br/>at most 8")]
    Q --> A
    subgraph T["One GPU thread, one loop"]
        A["Admit<br/>what fits"] --> P["Prefill<br/>read the prompts"]
        P -->|"new row"| D["Decode<br/>one token for every row"]
        D -->|"next turn"| A
        P <--> X[("Prefix cache<br/>system prompts")]
        D <--> B[("Batch KV cache<br/>at most 8 rows")]
    end
    D -->|"tokens, one queue per request"| R
```

The route answers bad requests (400, 404, 413), a full queue (429) and a model that is still loading (503) before any GPU work. One thread owns the model and repeats one loop: take waiting requests, read their prompts, then write one token for every running request. A long prompt is read in pieces with a decode step in between, so the others keep writing. A request can join or leave the batch while the others are in the middle of their answers.

The model code and the tokenizer come from mlx-lm. The loop, the batch KV cache, the prefix cache, the sampling and the API are mine. [docs/DESIGN.md](docs/DESIGN.md) follows one request through the code and says what happens when a part fails.

![The Load page: four users, twelve requests, orange is reading the prompt and blue is writing tokens](docs/images/load-view.png)

## Run it

You need an Apple Silicon Mac, Python 3.13 and Node 24. The first start downloads the model (about 1.75 GB).

```sh
make setup    # creates .env and .venv, installs the packages, builds the UI
make start    # API and UI on http://127.0.0.1:8000
```

Open http://127.0.0.1:8000, or send a request:

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"In one sentence, what is a KV cache?"}],"max_tokens":60,"temperature":0}'
```

The `openai` Python client works too, with only the base URL changed. Fields I do not support, such as `tools` and JSON mode, get a 400 that names the field ([docs/API.md](docs/API.md)). `make monitoring-up` starts Prometheus and a Grafana dashboard in Docker ([docs/OPERATIONS.md](docs/OPERATIONS.md#prometheus-and-grafana)).

## Tests

```sh
make lint        # ruff
make test        # the engine and the API on a fake model, no GPU
make test-gpu    # the real model; stop the server first
cd frontend && npm test
```

The most important test checks that a request gives the same tokens alone, in a batch, joining midway and next to a cancelled one. CI runs everything except the real-model tests on each push to `main` and each pull request, plus the UI build and dependency audits.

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
