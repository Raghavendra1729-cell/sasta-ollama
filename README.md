# Sasta Ollama

A small LLM inference server for Apple Silicon. I wrote it to understand what happens inside tools like Ollama and vLLM, and in particular how one GPU can serve several users at the same time.

It runs `mlx-community/Qwen2.5-3B-Instruct-4bit` on the Mac's GPU through MLX. The model code is mlx-lm's; the serving part is mine: the prefill and decode loop, my own batch KV cache, a prefix cache for repeated system prompts, and continuous batching, where requests join and leave a running batch while it decodes. It speaks the OpenAI chat completions format, so the official `openai` client works by changing the base URL. A React UI on the same port shows every token with its top-5 candidates and shows the batch filling and emptying live.

## How a request flows

```
client (curl, openai client, gateway, UI)
   |  POST /v1/chat/completions
   v
api/chat.py               route: validate, answer 400 / 404 / 413 / 429 before any GPU work
   |
services/completions.py   chat template, tokenize in a worker thread, build the request
   |
services/scheduler.py     bounded queue -> one GPU thread running one loop:
   |                        admit -> prefill (engine.py, prefix_cache.py)
   |                        -> one decode step for every row (batch.py, sampler.py)
   v
token events -> route -> JSON or SSE back to the client
```

The long version, with the batch cache layout, is in [docs/DESIGN.md](docs/DESIGN.md).

## What you need

- An Apple Silicon Mac (I use an M2 MacBook Air with 16 GB)
- Python 3.13 and Node 24
- Network on the first start: the model (about 1.75 GB) downloads to `~/.cache/huggingface`

## Start it

    make setup    # creates .env and .venv, installs the packages, builds the UI
    make start    # API and UI on http://127.0.0.1:8000

The server answers right away and loads the model in the background. Chat calls get a 503 until `curl http://127.0.0.1:8000/health` says `"model_loaded":true`.

## Use it

One request, from a second terminal:

    curl -s http://127.0.0.1:8000/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d '{"messages":[{"role":"user","content":"In one sentence, what is a KV cache?"}],"max_tokens":60,"temperature":0}'

What it printed on my Mac:

    {"id":"chatcmpl-f88bd60e98fb495ba9c5f884","object":"chat.completion","created":1797294618,"model":"mlx-community/Qwen2.5-3B-Instruct-4bit","choices":[{"index":0,"message":{"role":"assistant","content":"A KV cache is a data structure that stores key-value pairs for fast access, where both keys and values can be arbitrary data structures or objects."},"finish_reason":"stop"}],"usage":{"prompt_tokens":39,"completion_tokens":29,"total_tokens":68}}

The answer is the 3B model's and not a good one; the point is the shape. The same request with the official client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
reply = client.chat.completions.create(
    model="mlx-community/Qwen2.5-3B-Instruct-4bit",
    messages=[{"role": "user", "content": "In one sentence, what is a KV cache?"}],
    max_tokens=60,
    temperature=0,
)
print(reply.choices[0].message.content)
```

Open http://127.0.0.1:8000 for the UI: Playground (click a word to see the other tokens the model considered), Load (the batch live) and Checks. Settings are in `.env`; [docs/RUNBOOK.md](docs/RUNBOOK.md) lists them and [docs/API.md](docs/API.md) has every field and error. A request with a field I do not implement, like `tools`, gets a 400 that names the field instead of being ignored.

## Run the tests

    make lint        # ruff
    make test        # CPU tests on a fake model, no weights needed (what CI runs)
    make test-gpu    # real-model tests: same answer alone and in a batch, join, leave, cancel, openai client
    cd frontend && npm test && npm run build

Stop the server before `make test-gpu`; two processes would share the GPU. What each test checks is in [docs/TESTING.md](docs/TESTING.md).

## How it connects to my other two projects

A chat agent called Diablo calls my gateway (`~/Desktop/gateway`), and the gateway routes to this server as its provider `sasta`. The request path is Diablo -> gateway -> Sasta. The gateway owns keys and per-client rate limits. Sasta only limits what protects this Mac (batch size, queue length, context and body size) and answers 429 with `Retry-After` when its queue is full, so the gateway can try another provider. The settings I use for that, including the Docker case, are in [docs/RUNBOOK.md](docs/RUNBOOK.md).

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
- **Long prompts are slow.** The `long-burst` scenario sends 5, then 8, prompts of about 2,300 tokens at once with 64 max tokens, in both servers, medians of 3 runs at 5 and 8 users. Mine is batching on (`sasta-batching-on-long-burst-20261215-053859.json`, measured 05:38); `mlx_lm.server` is run with `--prompt-cache-size 0` (`mlx-lm-server-long-burst-20261215-084206.json`, measured 08:42, about three hours later, so the Mac's state may differ). Total tokens/sec: mine 7.8 and 5.4, `mlx_lm.server` 7.3 and 6.5. Median time to first token: mine 20.5 s and 44.2 s, `mlx_lm.server` 37.6 s and 54.1 s. Longest time to first token: mine 34.6 s and 85.3 s, `mlx_lm.server` 37.6 s and 54.1 s. Longest pause between two streamed chunks: mine 1480 ms and 2570 ms, `mlx_lm.server` 74 ms and 92 ms. Errors: none from mine; none from `mlx_lm.server` at 5 users, but at 8 users it had `ConnectError` on 1 of 8 requests in run 1 and 2 of 8 in run 3 (3 of 24 in all, 2 in the median run, which is the one the numbers above come from); run 2 had none. So total tokens/sec at 5 users is about even (7.8 against 7.3, and the ranges of the runs overlap); I am ahead on median time to first token at both, and on the longest wait at 5 users (by 3 s); `mlx_lm.server` is ahead on total tokens/sec at 8 users, on the longest wait at 8 users and on pauses between chunks at both. The 8-user total tokens/sec ranges of the 3 runs are 5.1 to 6.4 for mine and 6.4 to 7.7 for `mlx_lm.server`, and at 5 users they overlap (7.4 to 8.3 and 7.1 to 7.5). Mine had one 8-user run with a pause of 7.1 s; I do not know why.
- **Prefix cache.** With an 806-token system prompt, time to first token was 2396.6 ms cold and a median of 117.0 ms warm (4 warm requests, identical answers) ([file](bench/results/prefix-check-20261215-053950.json)).
- **Memory.** The most active memory sampled from `/v1/stats` was, over all individual runs of my server, 1.77 to 2.33 GB in the `distinct` and `shared-system` files and 2.76 to 3.08 GB in `long-burst`. `mlx_lm.server` has no memory figure because the stats endpoint is mine.

## What is not done

- No soak run with the current method, so I have not checked a long run for errors or memory growth.
- The `long-burst` comparison is one session per server, 3 runs each, about three hours apart, and I do not know why `mlx_lm.server` refused connections at 8 users there.
- First come, first served: a long answer holds its batch slot until it ends, and a long prompt pauses the running requests while it is read.
- One model, one Mac, not hosted anywhere. There is no tunnel for a gateway outside this Mac (the idea is in the runbook).
- `tools`, `response_format`, `logprobs`, `n > 1` and similar fields are not implemented (400).
- The UI has unit and component tests but no browser-level test.

## Docs

[Requirements](docs/REQUIREMENTS.md) · [Design](docs/DESIGN.md) · [Decisions](docs/DECISIONS.md) · [API](docs/API.md) · [Testing](docs/TESTING.md) · [Runbook](docs/RUNBOOK.md) · [Incidents](docs/incidents.md)
