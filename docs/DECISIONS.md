# Decisions

Each entry says what I picked, the alternative I did not pick, and why. Numbers are in [TESTING.md](TESTING.md) and the README, each from a file in `bench/results/`.

## Tools

What I used each tool for here.

- **MLX and mlx-lm** run the model on the Mac's GPU. The project is Apple Silicon only ([REQUIREMENTS.md](REQUIREMENTS.md)). I use mlx-lm for the Qwen2 model code and the tokenizer and write everything around it myself, because the serving loop and the batch cache were the point of the project ([D1](#d1-my-own-batch-kv-cache-left-padding-a-position-per-row)).
- **FastAPI and uvicorn** serve the HTTP API and the built UI from one port. The request body is a Pydantic model, and the fields I refuse are listed next to it in `schemas/chat.py` ([D9](#d9-refuse-what-i-do-not-implement)).
- **Server-sent events** carry streamed tokens, because that is the format the OpenAI client expects when `stream` is true.
- **Plain Python threads**: one GPU thread owns the model; I did not use a separate model process because every token would cross a process boundary ([D6](#d6-one-gpu-thread)). Tokenizing runs in a worker thread (`asyncio.to_thread`) because the tokenizer check showed that is safe ([D14](#d14-cheap-checks-before-tokenizing)).
- **Prometheus text on `/metrics`** gives request, token, queue and memory figures in the format Prometheus reads ([OPERATIONS.md](OPERATIONS.md#metrics)).
- **React, TypeScript and Vite** make the UI, with no libraries beyond React and the Geist fonts. A small Vite plugin reads `bench/results/*.json` at build time so the measured-results panel never holds a number I typed in ([frontend/README.md](../frontend/README.md)).
- **pytest with a fake model** runs the batching tests on the CPU, so CI needs no weights; the real-model tests are separate and run by hand ([TESTING.md](TESTING.md)). **Vitest** runs the UI's unit and component tests. **ruff** is the linter and formatter for the Python.
- **`mlx_lm.server`** is what I measure against, because it runs the same model file on the same runtime ([D16](#d16-what-the-benchmark-compares)).

## D1. My own batch KV cache: left padding, a position per row

**Picked.** Qwen2's attention only touches its cache through `offset` (for RoPE), `update_and_fetch` and `make_mask`, so I wrote a cache class with those three members and left the model code alone. Rows are left-padded so every row's newest token sits in the same column, and `offset` is an array with each row's real length. `mx.fast.rope` accepts an array offset, so each row's next token gets the position it would have alone. The mask hides each row's padding.

**Cost.** Every row is as wide as the longest one, in memory and in the attention of every step. One request with 8,000 tokens next to seven short ones takes 8 x 8,000 x 36,864 bytes, about 2.4 GB, for about 0.3 GB of real tokens. And when a request joins or leaves, the cache of all the rows that stay is copied: about 0.3 GB with 8 rows of 1,000 tokens. With at most 8 rows and short chats that is fine on this Mac.

**Alternatives.**

- Right padding with one shared counter: the shorter rows would get wrong positions.
- mlx-lm's own `BatchKVCache`. The idea is the same: read new prompts apart from the running batch, then join them with left padding. mlx-lm merges whole batches, mine adds one row at a time and keeps the padding as Python ints. Writing this part was the point of the project.
- Keeping the cache in small blocks anywhere in memory, as vLLM does. That needs no padding and no copies, but the attention code has to find the blocks, and I wanted to leave mlx-lm's model code alone.

## D2. Prefill: requests that arrive together share one forward pass

**Picked.** Each loop turn admits a group: waiting requests in arrival order, while they fit the free batch slots and the prefill budget in token positions (rows times the longest prompt), and while they all miss the prefix cache or all hit the same entry.

The group runs as one right-padded forward pass on a plain mlx-lm cache. Padding at the end of a row is never seen by its real tokens under the causal mask. Each row's real columns are then cut out and added to the batch as a new row.

A prompt bigger than the budget is prefilled alone, one chunk per turn, with a decode step for the running rows in between. The budget is `PREFILL_CHUNK_SIZE` (512) when nobody is writing and `PREFILL_CHUNK_BUSY` (128) when somebody is, because every running row waits for the pass.

**Alternatives.**

- One request per turn, which was the first version: a burst of 8 short prompts became 8 single-row passes, each followed by a decode step, and time to first token grew in a staircase.
- Putting prefill tokens and decode tokens in the same forward pass under one budget, as vLLM does: it needs attention over rows with different numbers of new tokens, which mlx-lm's model code does not do, so it would mean writing my own attention.
- Batching long prompts together: a long prompt is already compute-bound, so a second one in the same pass makes the first caller wait for both and gains little.

**Cost.** While a long prompt is read, every running row waits one chunk per turn. A smaller chunk makes that pause shorter and the prompt slower to read, since each chunk is followed by a decode step. And nobody else is admitted until that prompt is read, so a short request behind a long one waits for all of it, even when a slot is free. [TESTING.md](TESTING.md) section 4 has the numbers for 512 against 128, and `make join-pause` measures one join on its own.

## D3. Prefill never computes the output head

**Picked.** Prefill runs the prompt except its last token and evaluates only the cache. The last prompt token is fed by the next shared decode step, which produces the request's first generated token together with every other row's next token.

**Alternative.** Asking prefill for the last position's logits. Under lazy evaluation the vocabulary projection (151,936 outputs per position) only runs if its result is evaluated. Asking for the last position's logits still computed the head for every position in the chunk. Not evaluating the logits at all is the simplest way to skip it, and the first token costs no extra forward pass.

## D4. Decode runs one step ahead of the CPU

**Picked.** Each turn starts step n+1 on the GPU with `mx.async_eval`, built from step n's sampled tokens while they are still an `mx.array`, then reads step n's tokens with one `.tolist()` and does the per-row Python work (detokenizing, stop strings, sending events) while the GPU runs. A row that finished in step n is removed afterwards, so its step n+1 is wasted. Joins and leaves build the new batch arrays lazily and are evaluated with the next step. Before a prefill chunk the step in flight is read first, so a slow prefill never holds back tokens that are already computed. mlx-lm's generator works one step ahead in the same way.

**Alternative.** Evaluating each step before building the next: simpler, but the GPU sits idle during all the Python work.

## D5. One sampling graph for the whole batch

**Picked.** Greedy rows, temperature, top-k and top-p for every row are one lazy graph over the `(rows, vocab)` logits, with the settings as per-row arrays. The sort for top-k/top-p only runs when some row needs it, and top-5 candidates only when some row asked for `debug`. The whole step is read with one sync.

**Alternative.** Sampling row by row: the default request (temperature 0.7, top_p 0.9) paid a full-vocabulary sort and a blocking `.item()` per row per step.

## D6. One GPU thread

**Picked.** One thread owns the model, the batch and every forward pass. The API hands requests in through a bounded queue and gets events back through a per-request asyncio queue.

**Alternative.** Several threads calling the model: no gain on one GPU, and the batch would need locks around every step. A separate model process: no GIL sharing, but every token would cross a process boundary.

## D7. Limits: wait for a slot, 429 for a full queue

**Picked.** A request waits in the queue for a free batch slot. Only a full queue (`MAX_QUEUE` waiting) gets 429 with `Retry-After: 2`. Memory is bounded by the settings rather than checked at run time: KV costs 36,864 bytes per token (36 layers, keys and values, 2 heads of 128, float16), so `MAX_BATCH` 8 times `MAX_CONTEXT_TOKENS` 8192 is at most about 2.4 GB on top of the 1.75 GB model. MLX also keeps freed arrays for reuse, and by default that pool can grow to most of the Mac's memory, so I cap it at 1 GiB, which is 1.07 GB ([INCIDENTS.md](INCIDENTS.md), "Freed memory grew to 9 GB in a burst of long prompts"). `/v1/stats` shows the active memory and the size of this pool.

**Alternative.** The earlier memory check, which paused admission above a `MEMORY_LIMIT_GB`: with the default limit and these sizes it could never fire, and it ignored the freed arrays and other processes, so it looked like protection without being any.

## D8. Prefix cache for system prompts only

**Picked.** An LRU of system-prompt KV caches (8 entries, 512 MB, 5 minute TTL). A request whose system prompt is cached starts from a copy and reads only the rest. On a miss the system prompt is saved on the way ([DESIGN.md](DESIGN.md#prefix-cache)). D1's per-row positions are what let any row reuse an entry.

**Alternative.** Caching whole conversations including the answer, as `mlx_lm.server` does: it helps a client that repeats or continues a conversation, needs a prefix tree and more memory, and my callers (the gateway and Diablo) mostly share a system prompt rather than whole prompts.

## D9. Refuse what I do not implement

**Picked.** A fixed list of OpenAI fields that would change the answer, such as `tools`, `seed` and `response_format` with JSON, gets a 400 with code `unsupported_parameter` and the field in `param` ([API.md](API.md#other-fields) has the list). Any other field I do not know is ignored. Invalid bodies are 400 and an unknown model is 404, as OpenAI does.

**Alternatives.**

- Ignoring every field, which the first version did: a client asking for JSON got prose with a 200 and could not tell.
- Refusing every field I do not know: clients also send harmless ones, such as `user` and `metadata`.

**Why.** A gateway can send a 400 to another provider. Constrained decoding (a JSON grammar over the 151,936-token vocabulary) is out of scope.

## D10. Failures stay as small as they can

**Picked.** An error in one row's own work (detokenizing, stop strings) fails only that row. An error while prefilling fails only the requests in that pass. An error in the shared decode or sampling step fails every running row and resets the batch, because the shared cache can no longer be trusted. The loop keeps running.

**Alternative.** Failing the whole batch on any error. It is simpler, but one bad stop string would kill the other healthy requests.

## D11. What "same answer" means

**Picked.** At temperature 0 a request must give the same tokens alone and in a batch. The one allowed difference is a flip at a float16 near-tie: the solo run's top two logits are at most 0.05 apart (float16 values near 20 are 0.0156 apart) and the batch picked the runner-up. The real-model test prints where it happened. I allowed this after a join test flipped at a gap of 0.0156: the same flip happens on the older code too when the join lands on a different step, because the padding changes the order of additions in attention.

**Alternative.** Requiring identical tokens always. That fails on float16 near-ties, which the join test showed, and no change to my code would fix it.

## D12. Batching off is the same loop with a batch of 1

**Picked.** `BATCHING=off` sets the batch size to 1, so the load test compares batching against the same code instead of a second engine.

**Alternative.** A separate one-at-a-time engine for the baseline. That is two code paths, and the comparison would partly measure the difference between them.

## D13. Limits only protect this Mac; rate limiting belongs to the gateway

**Picked.** Sasta keeps only the limits that protect the machine it runs on: batch size, queue length (429 with `Retry-After` when full), context length, and message and body size. It has no keys per client and no per-client rate limits; my gateway does that. The server binds to `127.0.0.1`, and a Docker container reaches it through `host.docker.internal`. An optional `SHARED_SECRET` guards `/v1/*` and `/metrics`, sent as `X-Shared-Secret` or as a bearer token so an OpenAI client's `api_key` works. Clients get generic error messages; the log keeps the exception.

**Alternative.** Per-client token buckets inside Sasta: it would repeat what the gateway already does, and Sasta sees one caller, the gateway, not the real users.

## D14. Cheap checks before tokenizing

**Picked.** The body size cap, message count and length caps and the queue-room check all run before the prompt is tokenized, and tokenizing runs in a worker thread. `scripts/tokenizer_thread_check.py` showed the installed tokenizer gives identical results when shared across 8 threads: 15,360 encodes, 0 mismatches (`bench/results/tokenizer-thread-check.json`).

**Why.** The first version tokenized on the event loop before any check, so one huge body stalled every stream, and a request about to get 429 still paid for tokenizing.

## D15. A 1 ms GIL switch interval

**Picked.** The server calls `sys.setswitchinterval(0.001)` at start, and the route drains every queued event for a request at once.

**Alternative.** Python's default 5 ms switch interval.

**Why.** The GPU thread gives up the GIL on every MLX sync. With the default 5 ms interval it could wait behind the event loop formatting SSE chunks. This rests on one quick try with 8 users that was clearly faster. The code was older then, and I did not keep the numbers.

## D16. What the benchmark compares

**Picked.** My server with batching on and off, and `mlx_lm.server` on the same model file. Every request in a run uses a different question from `bench/questions.txt`, so no server can answer from a cache of a repeated prompt; `mlx_lm.server` runs with `--prompt-cache-size 0` in the `distinct` scenario and with its default cache in `shared-system`, where reusing a shared prefix is fair. Tokens are counted for both servers by encoding the returned text with the model's tokenizer, because `mlx_lm.server`'s usage counts the final stop token and mine does not. Percentiles are only reported where the sample supports them. The servers take turns and every run starts on a cool Mac, because this one has no fan.

**Alternative.** One server after the other, which made the last one look slower than it is ([INCIDENTS.md](INCIDENTS.md#my-load-test-flattered-my-own-server)). Or every user sending the same few prompts, which is what the first version of my load test did. It let `mlx_lm.server` answer repeats from its whole-conversation cache while mine read them again, so those results are deleted ([INCIDENTS.md](INCIDENTS.md#my-load-test-flattered-the-other-server)). Comparing with Ollama would mix in a different model file and runtime.

## D17. A recorded demo, and no hosted model

**Picked.** The [recorded demo](https://raghavendra1729-cell.github.io/sasta-ollama/) is a folder of static files on GitHub Pages. It plays two runs that I recorded on my Mac, and CI builds it from `main` and publishes it.

**What it means for a visitor.** You see what the server did, with the numbers of that run. You cannot ask a question of your own, and the page says that no model is running there.

**Alternatives.**

- Hosting the model. A rented GPU costs money every hour, and the free server that my other projects run on has none. I also wrote and measured this server for an Apple GPU only.
- A tunnel to my Mac. The page would be down whenever the Mac sleeps, and strangers would use my laptop.
- A video. Nobody can stop it at a word, and nobody can check its numbers.
