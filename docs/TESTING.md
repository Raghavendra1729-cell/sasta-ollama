# Testing

For an inference server, quality means three things: the output is right, the speed claims are true, and it stays up under load. Each has its own kind of check.

## 1. CPU tests (no model, run in CI)

    make test

These run the real `Batch`, `Engine`, `BatchScheduler` and API on top of a fake model (`backend/tests/fakes.py`). The fake speaks the same cache interface as mlx-lm's Qwen2: it calls `update_and_fetch`, reads `offset` for positions, and uses the mask from `make_mask` or the causal mask in prefill. In each layer a position's keys and values come from a hidden state, and the layer adds a sum over every column the mask lets it see to make the next layer's state. So a mixed-up row, a wrong position, a bug in one layer, a padding column that is not masked, or a wrong prefill mask all change the output. I checked that these tests can fail by breaking the mask and the padding handling on purpose and watching them go red.

| File | What it covers |
|---|---|
| `test_batch.py` | Batch cache shapes, left padding, per-row offsets, mask, adding rows shorter and longer than the batch, removing several rows and trimming shared padding, spare columns, index checks |
| `test_scheduler.py` | Same tokens alone and in a batch, same tokens as a plain unbatched run, join mid-way, leave from the middle, cancel while waiting / prefilling / decoding / with a step in flight, group prefill (same tokens as one at a time, the position budget, prefix hits and misses not mixed), a long prompt read in chunks with decode steps between, prefill never asks for logits, mixed sampling, prefix cache in a batch and its counters, queue and context limits, a one-token prompt, stop strings across tokens, errors in prefill, decode and one row's own work, shutdown, no idle spinning |
| `test_api.py` | OpenAI response and chunk shapes, usage chunk, debug fields, stop, 400 for every field I do not implement, ignored `user` and `metadata`, 404 for an unknown model, every error status and shape, 429 and size caps before tokenizing, body size limit (header and chunked), shared secret as header or bearer, 503 while loading and at shutdown, request id, Prometheus text, disconnect handling |
| `test_openai_client.py` | The official `openai` Python client against the app (fake model) on a real port, stream and non-stream |
| `test_loadtest_script.py` | `--url` with or without `/v1`, the message when the model list cannot be read, and the load test script's own self-test (percentiles, question hand-out, timing, labels) |
| `test_config_and_schema.py`, `test_sampler.py`, `test_stops.py`, `test_prefix_cache.py`, `test_logging.py` | Config validation and request schema, the batch sampler (greedy rows, top-k and top-p keep only the right tokens, top-5 only when asked), stop strings held back and cut, prefix cache LRU/TTL/clone, JSON logs |

The tests set their own environment and never read `.env`, so a developer's settings (for example a `SHARED_SECRET`) do not change the result.

Result on this machine (22 December 2026): 237 passed, 11 deselected (the real-model tests) in about 11 s.

## 2. Real-model tests (run locally)

    make test-gpu

These load `mlx-community/Qwen2.5-3B-Instruct-4bit` once per test file and run at temperature 0:

| Test | Pass bar |
|---|---|
| 8 prompts alone, then all 8 in one batch (prefilled together) | token-identical, except a flip at a float16 near-tie (DECISIONS.md D11), which the test prints |
| Solo run against a plain mlx-lm `KVCache` decode loop that does not use my batch code | token-identical |
| Request B joins after A has 20 tokens | both match their solo runs |
| Three requests, the middle one stops after 5 tokens | the other two match their solo runs |
| The middle of three rows is cancelled after 8 tokens | it stops; the other two match their solo runs |
| One greedy row and one row at temperature 1.2 | the greedy row matches its solo run |
| Two requests with a cached system prompt, after the request that cached it has finished | prefix cache hit, batched together, each matches its solo run |
| 20 sanity prompts (sums, capitals, repeat a word) alone and in batches of 8 | the expected answer appears in each |
| `openai` client, stream and non-stream | text, finish reason and usage; streamed text equals non-streamed text |

The batch tests also assert that some token was produced with a batch size above 1, so a silent fall back to one-at-a-time would fail.

Result (15 December 2026): 11 passed in about 45 s. The test prints a line when a near-tie flip happens; I did not capture that output in this run. In an earlier run the flip was for one prompt at step 11 with a gap of 0.0156 (DECISIONS.md D11).

## 3. Load test

All the numbers below are from files in `bench/results/`, each named next to the number. I ran each of these once on 15 December 2026, on AC power with nothing else running (the power source is written into every file, from `pmset -g batt`).

    make start                                  # BATCHING=on (default)
    make loadtest                               # scenario distinct, users 1, 2, 4, 8
    make loadtest ARGS="--scenario shared-system"
    make loadtest ARGS="--scenario long-burst"

    BATCHING=off make start
    make loadtest

    .venv/bin/mlx_lm.server --model mlx-community/Qwen2.5-3B-Instruct-4bit --port 8080 --prompt-cache-size 0
    make loadtest ARGS="--url http://127.0.0.1:8080/v1"

    make loadtest-compare                       # one table from every file in bench/results/

When `SHARED_SECRET` is set, export it in the shell first; `scripts/loadtest.py`, `scripts/prefix_cache_check.py` and the frontend scripts send it as `X-Shared-Secret`.

`--url` can be given with or without `/v1`. The second `mlx_lm.server` run, for `shared-system`, used its default prompt cache instead of `--prompt-cache-size 0`; the third, for `long-burst`, used `--prompt-cache-size 0` again. The command lines were these (the port and label are only what I typed, not a result):

    .venv/bin/mlx_lm.server --model mlx-community/Qwen2.5-3B-Instruct-4bit --port 8080 --prompt-cache-size 0
    make loadtest ARGS="--url http://127.0.0.1:8080/v1 --scenario long-burst --runs 3 --label mlx-lm-server-long-burst"

Method (`scripts/loadtest.py`): closed loop, each user sends streamed requests one after another, `max_tokens` 128, temperature 0, one warm-up request thrown away, each user count run 3 times with the median run reported and the min-max spread beside it. The label comes from the server: `/v1/stats` says whether batching is on, and a server without it is labelled `openai-server`.

- **Every request gets its own question.** The questions come from `bench/questions.txt` (240 lines), handed out in order across levels and runs, so no prompt is sent twice in one run and a server cannot answer from a cache of a repeated prompt. The file's hash is in each result.
- **Scenarios.** `distinct` has no system prompt. `shared-system` puts the same 200-token system prompt in front of every question, which is the case my prefix cache is for. `long-burst` sends 5, then 8, requests of about 2,300 tokens at once, one request per user with `max_tokens` 64, and no system prompt (the two committed `long-burst` files are older than that change and had it, see below); it shows how long the last of a burst waits for its first token and how long running rows pause.
- **The other server's prompt cache.** `mlx_lm.server` keeps up to `--prompt-cache-size` conversations (default 10), so a size of 0 keeps nothing. I checked this in its source (`mlx_lm/server.py` and `LRUPromptCache` in `mlx_lm/models/cache.py`, mlx-lm 0.32.2). `distinct` runs it with 0; `shared-system` runs it with the default, since reusing a shared prefix is fair there.
- **Counting tokens.** Both servers' answers are counted by encoding the returned text with the model's tokenizer. `mlx_lm.server`'s `usage` counts the final stop token and mine does not; each server's own count is kept in the file too.
- **What it reports.** Total tokens/sec; time to first token as median, min and max, with p95 only at 20 or more requests and p99 only at 100 or more; inter-token gaps between streamed chunks as the client sees them (p50 and the largest gap, which shows when running rows were held up); per-request decode speed; 429s; errors, including error frames inside a stream; and the most active memory seen in `/v1/stats` samples. A request that fails is counted as an error and left out of the time and speed numbers.

Result files:

| What | File |
|---|---|
| `distinct`, batching on | `sasta-batching-on-distinct-20261215-051416.json` |
| `distinct`, batching off | `sasta-batching-off-distinct-20261215-052446.json` |
| `distinct`, `mlx_lm.server` | `mlx-lm-server-distinct-20261215-054519.json` |
| `shared-system`, batching on | `sasta-batching-on-shared-system-20261215-053152.json` |
| `shared-system`, `mlx_lm.server` | `mlx-lm-server-shared-system-20261215-054836.json` |
| `long-burst`, batching on | `sasta-batching-on-long-burst-20261215-053859.json` |
| `long-burst`, `mlx_lm.server` | `mlx-lm-server-long-burst-20261215-084206.json` |

The tables are in the README, with the numbers read from these files by `make loadtest-compare`. Extra figures from the same files:

- **Spread at 8 users in `distinct`** (min to max of 3 runs, total tok/s): batching on 136.8 to 161.2, batching off 22.7 to 30.1, `mlx_lm.server` 89.5 to 97.6.
- **Longest gap between two streamed chunks** (ms, median run), users 1, 2, 4, 8 in `distinct`: batching on 31, 237, 793, 1357; batching off 29, 43, 42, 62; `mlx_lm.server` 27, 71, 86, 2857.
- **Errors.** None from my server in any run, and no 429s anywhere. `mlx_lm.server` had `ConnectError` on 1 or 2 of 24 requests in 4 of its 6 runs at 8 users (`distinct` run 3, `shared-system` runs 1 to 3).
- **Batching off at 8 users.** With batching off the work per request is the same at every level, so total tok/s should stay flat. It was 43.8, 43.4, 43.0 for 1, 2 and 4 users and 30.0 at 8 (runs 22.7, 30.0, 30.1), and per-request speed fell from 47.2 to 33.3 tok/s. I do not know why. The level runs last and the Mac is a fanless MacBook Air, so heat is a guess I did not test; I did not read the chip temperature, and I have no run of this level on its own after a rest.
- **Batching on at 8 users** gives 157.6 tok/s against 43.6 for one user, 3.6x. I have not measured how fast the model alone runs 8 rows, so I cannot say how much of the gap to 8x is lost in my serving path.
- **TTFT.** With batching off the median time to first token grows with the queue (228, 3149, 9081, 29982 ms for 1, 2, 4, 8 users); with batching on it is 228, 411, 635, 1495 ms. Both are in the `distinct` files.
- **`long-burst`, side by side** (median run of 3; `sasta-batching-on-long-burst-20261215-053859.json` measured 05:38 and `mlx-lm-server-long-burst-20261215-084206.json` measured 08:42, both on AC power, so about three hours apart). I measured these numbers before I fixed the script, and the comparison was not fair to `mlx_lm.server`. The old `scripts/loadtest.py` put the system prompt (204 tokens with its chat template markers) in front of every `long-burst` prompt and its warm-up request left that prefix in my server's cache, while `mlx_lm.server` ran with `--prompt-cache-size 0`, so my server got a cached system prompt the other server did not get. Computed from token counts, not measured: with the chat template the prompts were 2,599 to 2,682 tokens, so my server could skip at most 204 of them per request, 7.6% to 7.8% of the prompt; the files do not record cache hits and I did not measure what that is worth in time. The script now sends the system prompt only in `shared-system`, so these two files cannot be reproduced with it, and I have not rerun the comparison with the fixed script. At 5 users, mine against `mlx_lm.server`: total tok/s 7.8 and 7.3; median time to first token 20482 and 37608 ms; longest time to first token 34631 and 37611 ms; longest gap between chunks 1480 and 74 ms; errors 0 and 0. At 8 users: total tok/s 5.4 and 6.5; median time to first token 44164 and 54104 ms; longest 85346 and 54107 ms; longest gap 2570 and 92 ms; errors 0 and 2 (of 8). Total tok/s at 5 users is about even (7.8 against 7.3, ranges overlap). Mine is ahead on median time to first token at both, and longest wait at 5 users; `mlx_lm.server` is ahead on total tok/s at 8 users, longest wait at 8 users and gaps at both. Time to first token is where a skipped prefix helps me, so with the caveat above I do not count the long-prompt result as a clear win either way. Spread of the 3 runs, total tok/s: 5 users 7.4 to 8.3 (mine) and 7.1 to 7.5; 8 users 5.1 to 6.4 and 6.4 to 7.7. My worst gap in any run was 7084 ms (8 users, run 2); I do not know why.
- **`mlx_lm.server` errors in `long-burst`.** `ConnectError` on 1 of 8 requests in run 1 and 2 of 8 in run 3 at 8 users (3 of 24); none at 5 users, and none from my server. Failed requests are left out of its numbers, so its median time to first token at 8 users comes from 6 requests in the median run.
- **Not measured:** which part of the pauses at 2 and 4 users comes from prompt reading and which from Python work in my loop; why `mlx_lm.server` refuses some connections at 8 users (in `distinct`, `shared-system` and `long-burst`).

## 4. Prefix cache check

    make prefix-check

Clears the cache, sends a request with a long system prompt cold, then warm 4 times, and prints cold TTFT, median warm TTFT, the ratio, and whether cold and warm answers are identical text.

Result (`bench/results/prefix-check-20261215-053950.json`, AC power): 806 prompt tokens, cold TTFT 2396.6 ms, median of 4 warm requests 117.0 ms, answers identical.

## 5. Tokenizer thread check

`scripts/tokenizer_thread_check.py` encodes 64 prompts 30 times each from 8 threads and compares every result with the single-threaded one: 15,360 encodes, 0 errors, 0 mismatches (`bench/results/tokenizer-thread-check.json`). It is why tokenizing can run in a worker thread (DECISIONS.md D14). It checks correctness, not speed.

## 6. UI

    cd frontend && npm test

29 test files, 157 tests (Vitest and Testing Library). They cover the SSE parser behind `streamChat` (a frame split mid-line, CRLF line endings, an error frame, `[DONE]` with finish reason and usage, a stream that closes before `[DONE]`), the stats poller, and component tests for the token timeline, the recorded-run player, the "Measured on this Mac" panel and the error states. CI runs them after the build.

The Checks page holds live checks that call the real server; they are not unit tests.

## 7. Prefill and the output head

Prefill runs every prompt token except the last and evaluates only the KV cache, so MLX never computes the vocabulary projection for those positions; the last prompt token goes through the next decode step (DECISIONS.md D3). `test_scheduler.py` checks that prefill evaluates only the cache, and the real-model tests check the answers did not change.

## What I have not measured

- A long run (soak) with the current method: errors and memory over several minutes at 8 users. `make loadtest ARGS="--users 8 --duration 180 --label soak"` does it; I have no result file for it.
- `long-burst` on both servers with the fixed script, where neither gets a cached system prompt. The two files I have were measured with the old script, which gave my server a cached 204-token system prompt that `mlx_lm.server` did not get; I have not rerun them. They are also three hours apart and one session per server, 3 runs each.
- Temperature of the chip, so the drop of batching off at 8 users is unexplained.
- Anything on battery power, on another Mac, or with another model.
- The UI in an automated browser test; only its unit and component tests run. The screenshots in the README are from the UI served by the running server.
