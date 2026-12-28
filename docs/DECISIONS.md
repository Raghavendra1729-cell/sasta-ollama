# Decisions

Each entry says what I picked, what it costs, and what I did not pick and why. The numbers are in [TESTING.md](TESTING.md).

## Tools

- **MLX and mlx-lm** run the model on the Mac's GPU. The Qwen2 model code and the tokenizer are from mlx-lm, and I wrote everything around them myself.
- **FastAPI and uvicorn** serve the HTTP API and the built UI from one port.
- **Server-sent events** carry the streamed tokens, because that is what the OpenAI client expects when `stream` is true.
- **Prometheus text on `/metrics`**, because Prometheus reads it as it is and Grafana can draw it.
- **React, TypeScript and Vite** make the UI, with no libraries beyond React and the Geist fonts.
- **pytest** runs the batching tests on the CPU with a fake model, so CI needs no weights. **Vitest** tests the UI, and **ruff** checks and formats the Python.

## D1. My own batch KV cache: left padding, a position per row

**Picked.** Qwen2's attention only touches its cache through `offset`, `update_and_fetch` and `make_mask`, so I wrote a cache class with those three and left the model code alone. Rows are padded on the left, so every row's newest token sits in the same column, and each row has its own position. [DESIGN.md](DESIGN.md#the-batch-kv-cache) shows it with an example.

**Cost.** Every row is as wide as the longest one, in memory and in the attention of every step. One token takes 36,864 bytes (36 layers, keys and values, 2 heads of 128 numbers, 2 bytes each). So one request with 8,000 tokens next to seven short ones takes 8 x 8,000 x 36,864 bytes, about 2.4 GB, for about 0.3 GB of real tokens. And when a request joins or leaves, the cache of all the rows that stay is copied: about 0.3 GB with 8 rows of 1,000 tokens. With at most 8 rows and short chats that is fine on this Mac.

**Alternatives.**

- Right padding with one counter for all rows: the shorter rows would get wrong positions.
- mlx-lm's own `BatchKVCache`. It also pads on the left, but it merges whole batches, and mine adds one row at a time. Writing this part was the point of the project.
- Keeping the cache in small blocks anywhere in memory, as vLLM does. That needs no padding and no copies, but the attention code has to find the blocks, and I wanted to leave mlx-lm's model code alone.

## D2. Prefill: requests that arrive together share one forward pass

**Picked.** Waiting requests are read in one pass while they fit the free slots and a budget of token positions. A prompt bigger than the budget is read alone, one chunk per turn, with a decode step for the running rows in between. The budget is `PREFILL_CHUNK_SIZE` (512) when nobody is writing and `PREFILL_CHUNK_BUSY` (128) when somebody is, because every running row waits for the pass. [DESIGN.md](DESIGN.md#the-loop) has the steps.

**Cost.** While a long prompt is read, every running row waits one chunk per turn. A smaller chunk makes that pause shorter and the prompt slower to read, since each chunk is followed by a decode step. And nobody else is admitted until that prompt is read, so a short request behind a long one waits for all of it, even when a slot is free. [TESTING.md](TESTING.md#4-before-and-after-two-engine-changes) has the numbers for 512 against 128.

**Alternatives.**

- One request per turn, which was the first version. A burst of 8 short prompts became 8 passes, each followed by a decode step, and the time to first token grew like a staircase.
- Prompt tokens and decode tokens in the same forward pass, as vLLM does. That needs attention over rows with different numbers of new tokens, which mlx-lm's model code does not do.
- Several long prompts in one pass. One long prompt already keeps the GPU busy, so a second one gains little and makes the first caller wait for both.

## D3. Prefill never computes the output head

**Picked.** Prefill reads the prompt except its last token, and only the cache is computed. The last prompt token goes into the next decode step, which gives the request its first token together with the next token of every other row. So the first token costs no extra pass.

**Alternative.** Asking prefill for the scores of the last position. MLX only computes what is asked for, but asking for that one position still ran the output head (151,936 scores) for every position of the chunk.

## D4. Decode runs one step ahead of the CPU

**Picked.** Each turn starts the next step on the GPU before Python reads the tokens of the last one. While the GPU works, Python turns those tokens into text, checks the stop strings and sends the events. mlx-lm's own generator does the same.

**Cost.** A row that has finished is still part of the step that is already running, so one token for it is computed and thrown away.

**Alternative.** Finishing each step before starting the next: simpler, but the GPU has nothing to do during all the Python work.

## D5. One sampling graph for the whole batch

**Picked.** The next tokens of all rows, greedy or with temperature, top-k and top-p, are picked in one computation on the GPU, and Python reads the result once per step. Each row has its own settings in it. The sort for top-k and top-p only runs when some row needs it.

**Alternative.** Sampling row by row, which was the first version. With the default settings (temperature 0.7, top_p 0.9) every row paid a sort of the whole vocabulary and made Python wait for the GPU, in every step.

## D6. One GPU thread

**Picked.** One thread owns the model, the batch and every forward pass. The API hands requests in through a bounded queue and gets events back through one asyncio queue per request.

**Alternatives.**

- Several threads that call the model: no gain on one GPU, and the batch would need locks around every step.
- A separate process for the model: it would not share Python's GIL with the API, but every token would cross a process boundary.

## D7. Limits: wait for a slot, 429 for a full queue

**Picked.** A request waits in the queue for a free batch slot, and only a full queue (`MAX_QUEUE` waiting) gets 429. Memory is bounded by the settings and not checked at run time: `MAX_BATCH` 8 times `MAX_CONTEXT_TOKENS` 8192 at 36,864 bytes per token is at most about 2.4 GB, on top of the 1.75 GB model. MLX also keeps freed arrays for reuse, and by default that pool can grow to most of the Mac's memory, so I cap it at 1 GiB, which is 1.07 GB ([INCIDENTS.md](INCIDENTS.md#freed-memory-grew-to-9-gb-in-a-burst-of-long-prompts)).

**Alternative.** Not admitting anybody above a `MEMORY_LIMIT_GB`, which the first version did. With these sizes it could never fire, and it ignored the freed arrays, so it looked like protection without being any.

## D8. Prefix cache for system prompts only

**Picked.** The server keeps the KV cache of up to 8 system prompts (512 MB together, 5 minutes after the last use). A request whose system prompt is cached starts from a copy and reads only the rest ([DESIGN.md](DESIGN.md#prefix-cache)).

**Alternative.** Caching whole conversations including the answer, as `mlx_lm.server` does. It helps a client that repeats or continues a conversation, but it needs a prefix tree and more memory. The requests from my other projects mostly share a system prompt and not the whole prompt.

## D9. Refuse what I do not implement

**Picked.** A fixed list of OpenAI fields that would change the answer, such as `tools`, `seed` and `response_format` with JSON, gets a 400 that names the field ([API.md](API.md#other-fields) has the list). Any other field I do not know is ignored.

**Alternatives.**

- Ignoring every field, which the first version did: a client that asked for JSON got prose with a 200 and could not tell. After a 400 my gateway tries another provider.
- Refusing every field I do not know: clients also send harmless ones, such as `user` and `metadata`.
- Building JSON mode. The server would have to work out at every step which of the 151,936 tokens may come next, and that is out of scope.

## D10. Failures stay as small as they can

**Picked.** An error in one row's own work fails only that row, and an error while reading prompts fails only the requests in that pass. Only an error in the shared decode step fails every running row, because the shared cache can no longer be trusted. The loop goes on in all three cases ([DESIGN.md](DESIGN.md#when-a-part-fails) has the table).

**Alternative.** Failing the whole batch on any error. It is simpler, but one bad stop string would end the healthy requests too.

## D11. What "same answer" means

**Picked.** At temperature 0 a request must give the same tokens alone and in a batch. One difference is allowed: where two tokens are almost equally likely, the batch may pick the other one. A batch has other shapes and padding, so the GPU adds the same numbers in another order, and float16 rounds the sum a little differently. The real-model tests allow this only when the top two scores of the solo run are at most 0.05 apart (float16 values near 20 are 0.0156 apart).

**Alternative.** Requiring identical tokens always. A join test failed on such a pair, with a gap of 0.0156. The older code flips there too when the join lands on a different step, so no change to my code would fix it ([INCIDENTS.md](INCIDENTS.md#a-join-test-flipped-one-token)).

## D12. Batching off is the same loop with a batch of 1

**Picked.** `BATCHING=off` sets the batch size to 1, so the load test compares batching against the same code.

**Alternative.** A separate one-at-a-time engine for the baseline. The comparison would then partly measure the difference between two engines.

## D13. Limits only protect this Mac; rate limiting belongs to the gateway

**Picked.** Sasta keeps only the limits that protect the machine it runs on: batch size, queue length, context length, and message and body size. My gateway has the keys and the rate limits per client. The server listens on `127.0.0.1` only, and an optional `SHARED_SECRET` guards `/v1/*` and `/metrics`.

**Alternative.** Rate limits per client inside Sasta. That repeats what the gateway already does, and Sasta sees one caller, the gateway, and not the real users.

## D14. Cheap checks before tokenizing

**Picked.** The limits on body and message size and the check for room in the queue run before the prompt is tokenized. Tokenizing itself runs in a worker thread. The tokenizer gives the same results when 8 threads share it ([TESTING.md](TESTING.md#7-tokenizer-thread-check)).

**Why.** The first version tokenized on the event loop before any check, so one huge body stalled every stream, and a request about to get 429 still paid for tokenizing.

## D15. A 1 ms GIL switch interval

**Picked.** The server calls `sys.setswitchinterval(0.001)` at start, and the route sends everything that is queued for a request at once.

**Why.** Only one Python thread runs at a time, the one that holds the GIL. The GPU thread gives it up whenever it waits for MLX, and with Python's default of 5 ms it can then wait behind the event loop, which formats the stream. This rests on one quick try with 8 users that was clearly faster. The code was older then, and I did not keep the numbers.

## D16. What the benchmark compares

**Picked.** My server with batching on and off, and `mlx_lm.server`, because it runs the same model file on the same runtime. The servers take turns, every run starts on a cool Mac, and every request has its own question. [TESTING.md](TESTING.md#3-load-test) has the method.

**Alternatives.**

- One server after the other, which made the last one look slower than it is ([INCIDENTS.md](INCIDENTS.md#my-load-test-flattered-my-own-server)).
- Every user sending the same few prompts, which my first load test did. `mlx_lm.server` answered the repeats from its cache while mine read them again ([INCIDENTS.md](INCIDENTS.md#my-load-test-flattered-the-other-server)).
- Comparing with Ollama. That would mix in a different model file and runtime.

## D17. A recorded demo, and no hosted model

**Picked.** The [recorded demo](https://raghavendra1729-cell.github.io/sasta-ollama/) is a folder of static files on GitHub Pages. It plays two runs that I recorded on my Mac. CI builds it from `main` and publishes it.

**Cost.** A visitor sees what the server did, with the numbers of that run, but cannot ask a question of his own. The page says that no model is running there.

**Alternatives.**

- Hosting the model. A rented GPU costs money every hour, and the free server that my other projects run on has none. I also wrote and measured this server for an Apple GPU only.
- A tunnel to my Mac. The page would be down whenever the Mac sleeps, and strangers would use my laptop.
- A video. Nobody can stop it at a word, and nobody can check its numbers.
