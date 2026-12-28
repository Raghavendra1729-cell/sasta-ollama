# Testing

For an inference server, quality means three things: the output is right, the speed claims are true, and it stays up under load. Each has its own kind of check.

## 1. CPU tests (no model, run in CI)

```sh
make test
```

These run the real `Batch`, `Engine`, `BatchScheduler` and API on top of a fake model (`backend/tests/fakes.py`).

The fake speaks the same cache interface as mlx-lm's Qwen2: it calls `update_and_fetch`, reads `offset` for positions, and uses the mask from `make_mask` or the causal mask in prefill. In each layer a position's keys and values come from a hidden state, and the layer adds a sum over every column the mask lets it see to make the next layer's state.

So a mixed-up row, a wrong position, a bug in one layer, a padding column that is not masked, or a wrong prefill mask all change the output. I checked that these tests can fail by breaking the mask and the padding handling on purpose and watching them go red.

| File | What it covers |
|---|---|
| `test_batch.py` | The batch cache: shapes, padding, offsets, mask, adding and removing rows |
| `test_scheduler.py` | The loop: joins, leaves, prefill, limits, failures |
| `test_api.py` | The HTTP side: formats, refusals, limits, disconnects |
| `test_openai_client.py` | The official `openai` Python client against the app (fake model) on a real port, stream and non-stream |
| `test_loadtest_script.py` | The load test script: percentiles, handing out questions, timing, labels |
| `test_monitoring.py` | Metric names in the dashboard and the alerts, log lines |
| `test_join_pause_script.py` | The join-pause script finds the longest gap |
| `test_quiet_mac.py`, `test_servers_script.py` | No measuring on battery or on a busy or warm Mac, and every server starts with its default settings |
| `test_record_demo_script.py`, `test_compare_servers_script.py` | The recorder and the comparison in turns, with servers that answer at once |
| `test_readme_numbers.py` | The table and the chart in the README are the ones from the result files |
| `test_config_and_schema.py` | Config validation and request schema |
| `test_sampler.py` | Greedy rows, top-k and top-p keep only the right tokens, top-5 only when asked |
| `test_stops.py` | Stop strings held back and cut |
| `test_prefix_cache.py` | Prefix cache LRU, TTL and clone |
| `test_logging.py` | JSON logs |

In more detail:

- **Batch cache.** Left padding, per-row offsets, rows shorter and longer than the batch, removing several rows and trimming shared padding, spare columns, index checks.
- **Same answer.** The same tokens alone and in a batch, and the same as a plain unbatched run.
- **Joining and leaving.** Join mid-way, leave from the middle, cancel while waiting, prefilling, decoding or with a step in flight.
- **Prefill.** A group gives the same tokens as one at a time, keeps to the position budget and does not mix prefix hits and misses. A long prompt is read in chunks with decode steps between. Only the cache is evaluated, and logits are never asked for.
- **Other scheduler cases.** Mixed sampling, the prefix cache in a batch and its counters, queue and context limits, a one-token prompt, stop strings across tokens, errors in prefill, decode and one row's own work, shutdown, no idle spinning.
- **API format.** OpenAI response and chunk shapes, usage chunk, debug fields, stop, request id, Prometheus text.
- **API refusals.** 400 for every field I do not implement, ignored `user` and `metadata`, 404 for an unknown model, every error status and shape.
- **API limits.** 429 and size caps before tokenizing, body size limit (header and chunked), shared secret as header or bearer, 503 while loading and at shutdown, and a client that leaves frees its row, with and without `stream`.
- **Scripts.** The load test says what is wrong when it cannot read the model list. The join-pause script stops when a request failed or the two streams did not overlap. The comparison keeps the rounds it has finished when a later one fails.
- **Monitoring.** Every metric name in the Grafana dashboard and the alerts is exported, prompt-reading passes are counted, and each request logs its start, finish or failure with its id.

The tests set their own environment and never read `.env`, so a developer's settings (for example a `SHARED_SECRET`) do not change the result.

Result on this machine (29 December 2026): 298 passed, 12 deselected (the real-model tests) in about 18 s.

## 2. Real-model tests (run locally)

```sh
make test-gpu
```

These load `mlx-community/Qwen2.5-3B-Instruct-4bit` once per test file and run at temperature 0. "The same tokens" allows one thing, a flip at a float16 near-tie, and the test then prints where it was ([D11](DECISIONS.md#d11-what-same-answer-means)).

| Test | Pass bar |
|---|---|
| 8 prompts alone, then all 8 in one batch (prefilled together) | the same tokens |
| Solo run against a plain mlx-lm `KVCache` decode loop that does not use my batch code | the same tokens |
| Request B joins after A has 20 tokens | both give the same tokens as alone |
| Three requests, the middle one stops after 5 tokens | the other two give the same tokens as alone |
| The middle of three rows is cancelled after 8 tokens | it stops; the other two give the same tokens as alone |
| One greedy row and one row at temperature 1.2 | the greedy row gives the same tokens as alone |
| Two requests with a cached system prompt, after the request that cached it has finished | prefix cache hit, batched together, the same tokens as alone |
| 20 sanity prompts (sums, capitals, repeat a word) alone and in batches of 8 | the expected answer appears in each |
| A long prompt joins a running request and is read in small chunks | the same tokens as alone |
| `openai` client, stream and non-stream | text, finish reason and usage; streamed text equals non-streamed text |

The batch tests also assert that some token was produced with a batch size above 1, so a silent fall back to one-at-a-time would fail.

Result (27 December 2026): 12 passed in 50 s. In an earlier run one prompt had a near-tie flip at step 11 with a gap of 0.0156 ([D11](DECISIONS.md#d11-what-same-answer-means)).

## 3. Load test

All the numbers in this section are from files in `bench/results/`, each named next to the number. I ran each of these once on 15 December 2026, before the two engine changes in section 4, on AC power with nothing else running (the power source is written into every file, from `pmset -g batt`).

```sh
make start                                  # BATCHING=on (default)
make loadtest                               # scenario distinct, users 1, 2, 4, 8
make loadtest ARGS="--scenario shared-system"
make loadtest ARGS="--scenario long-burst"

BATCHING=off make start
make loadtest

.venv/bin/mlx_lm.server --model mlx-community/Qwen2.5-3B-Instruct-4bit --port 8080 --prompt-cache-size 0
make loadtest ARGS="--url http://127.0.0.1:8080/v1 --label mlx-lm-server-distinct"

make loadtest-compare                       # one table from every file in bench/results/
```

When `SHARED_SECRET` is set, export it in the shell first. The scripts that call a running server send it as `X-Shared-Secret`.

`--url` can be given with or without `/v1`. For `shared-system`, `mlx_lm.server` ran with its default prompt cache, without `--prompt-cache-size 0`.

### Method

`scripts/loadtest.py` runs a closed loop: each user sends streamed requests one after another, with `max_tokens` 128 and temperature 0. One warm-up request is thrown away. Each user count runs 3 times, and the median run is reported with the min-max spread beside it. The label comes from the server: `/v1/stats` says whether batching is on, and a server without it is labelled `openai-server`.

- **Every request gets its own question.** The questions come from `bench/questions.txt` (240 lines), handed out in order across levels and runs, so no prompt is sent twice in one run and a server cannot answer from a cache of a repeated prompt. The file's hash is in each result.
- **Scenarios.** `distinct` has no system prompt. `shared-system` puts the same 200-token system prompt in front of every question, which is the case my prefix cache is for. `long-burst` sends 5, then 8, requests of about 2,450 tokens at once, one request per user with `max_tokens` 64; it shows how long the last of a burst waits for its first token and how long running rows pause.
- **The other server's prompt cache.** `mlx_lm.server` keeps up to `--prompt-cache-size` conversations (default 10), so a size of 0 keeps nothing. I checked this in its source (`mlx_lm/server.py` and `LRUPromptCache` in `mlx_lm/models/cache.py`, mlx-lm 0.32.2). `distinct` runs it with 0; `shared-system` runs it with the default, since reusing a shared prefix is fair there.
- **Counting tokens.** Both servers' answers are counted by encoding the returned text with the model's tokenizer. `mlx_lm.server`'s `usage` counts the final stop token and mine does not; each server's own count is kept in the file too.
- **What it reports.** Total tokens/sec; time to first token as median, min and max, with p95 only at 20 or more requests and p99 only at 100 or more; inter-token gaps between streamed chunks as the client sees them (p50 and the largest gap, which shows when running rows were held up); per-request decode speed; 429s; errors, including error frames inside a stream; and the most active memory seen in `/v1/stats` samples. A request that fails is counted as an error and left out of the time and speed numbers.

### Result files

| What | File |
|---|---|
| `distinct`, batching on | `sasta-batching-on-distinct-20261215-051416.json` |
| `distinct`, batching off | `sasta-batching-off-distinct-20261215-052446.json` |
| `distinct`, `mlx_lm.server` | `mlx-lm-server-distinct-20261215-054519.json` |
| `shared-system`, batching on | `sasta-batching-on-shared-system-20261215-053152.json` |
| `shared-system`, `mlx_lm.server` | `mlx-lm-server-shared-system-20261215-054836.json` |
| `long-burst`, batching on | `sasta-batching-on-long-burst-20261215-053859.json` |
| `long-burst`, `mlx_lm.server` | `mlx-lm-server-long-burst-20261215-084206.json` |

The `distinct` table is in the README. The numbers are read from these files by `make loadtest-compare`.

### Results: `shared-system`

The same 200-token system prompt in front of every question, batching on against `mlx_lm.server` with its default prompt cache:

| Users | Sasta tok/s (TTFT p50 ms) | `mlx_lm.server` tok/s (TTFT p50 ms) |
|---|---|---|
| 1 | 39.8 (147) | 36.0 (173) |
| 2 | 46.8 (275) | 42.3 (402) |
| 4 | 68.7 (304) | 60.0 (385) |
| 8 | 113.8 (323) | 99.6 (570) |

Files: [Sasta](../bench/results/sasta-batching-on-shared-system-20261215-053152.json), [mlx_lm.server](../bench/results/mlx-lm-server-shared-system-20261215-054836.json).

### More figures from the same files

- **Against `mlx_lm.server`.** My total tokens/sec is higher at every user count in `distinct` and `shared-system` (1.7x and 1.14x at 8 users), and my median time to first token is lower, by only 21 and 15 ms at 1 and 2 users in `distinct`.
- **Memory.** The most active memory in the `/v1/stats` samples was 1.77 to 2.33 GB in the `distinct` and `shared-system` files and 2.76 to 3.08 GB in `long-burst`. `mlx_lm.server` has no figure because the endpoint is mine.
- **Spread at 8 users in `distinct`** (min to max of 3 runs, total tok/s): batching on 136.8 to 161.2, batching off 22.7 to 30.1, `mlx_lm.server` 89.5 to 97.6.
- **Longest gap between two streamed chunks** (ms, median run), users 1, 2, 4, 8 in `distinct`: batching on 31, 237, 793, 1357; batching off 29, 43, 42, 62; `mlx_lm.server` 27, 71, 86, 2857.
- **Errors.** None from my server in any run, and no 429s anywhere. `mlx_lm.server` had `ConnectError` on 1 or 2 of 24 requests in 4 of its 6 runs at 8 users (`distinct` run 3, `shared-system` runs 1 to 3).
- **Batching off at 8 users.** The work per request is the same at every level, but the median gap between tokens was 21 ms at 4 users and 30 ms at 8. The 8-user runs come last and this Mac has no fan, so heat is the likely reason. That is why I compare batching with the 43.0 tok/s of batching off at 4 users and not with the 30.0 at 8 (runs 22.7, 30.0, 30.1). The same heat may have slowed `mlx_lm.server` at 8 users in `distinct`, where its median gap was 63 ms against 45 ms in `shared-system`, so the rows for 1 to 4 users are the safer comparison.
- **Batching on at 8 users** gives 157.6 tok/s against 43.6 for one user, 3.6x.

### Results: `long-burst`

Median run of 3, about three hours apart. Read it with one difference in mind: the script then put the 204-token system prompt in front of these prompts too, and my server had it cached while `mlx_lm.server` ran with its prompt cache off, so my server could skip up to 7.8% of each prompt. The script now sends the system prompt only in `shared-system`.

| Measure | 5 users, mine | 5 users, `mlx_lm.server` | 8 users, mine | 8 users, `mlx_lm.server` |
|---|---|---|---|---|
| total tok/s | 7.8 | 7.3 | 5.4 | 6.5 |
| median time to first token | 20.5 s | 37.6 s | 44.2 s | 54.1 s |
| longest time to first token | 34.6 s | 37.6 s | 85.3 s | 54.1 s |
| longest gap between chunks | 1480 ms | 74 ms | 2570 ms | 92 ms |

My longest gap in any of these runs was 7084 ms (8 users, run 2).

`mlx_lm.server` had errors here: `ConnectError` on 1 of 8 requests in run 1 and 2 of 8 in run 3 at 8 users (3 of 24); none at 5 users, and none from my server. Failed requests are left out of its numbers, so its median time to first token at 8 users comes from 6 requests in the median run.

## 4. Before and after two engine changes

In December I changed two things: a prompt is read 128 tokens at a time, not 512, while others are writing ([D2](DECISIONS.md#d2-prefill-requests-that-arrive-together-share-one-forward-pass)), and MLX's pool of freed arrays is capped at 1 GB ([INCIDENTS.md](INCIDENTS.md)). To compare, I ran the old and the new code with the same script on AC power on 26 and 27 December, one run each in the order new, old, old, new, with a rest before each. The Mac was not empty (Docker and other apps were open, load average 2 to 4), so I only compare these runs with each other. Files: `bench/results/changes/`.

`distinct`, two runs each:

| Users | Measure | Before | After |
|---|---|---|---|
| 4 | total tok/s | 86.3, 86.8 | 88.2, 84.5 |
| 4 | median time to first token | 724, 726 ms | 562, 654 ms |
| 4 | longest gap between chunks | 991, 981 ms | 496, 509 ms |
| 8 | total tok/s | 107.1, 127.8 | 128.3, 125.8 |
| 8 | median time to first token | 2364, 1630 ms | 1056, 1071 ms |
| 8 | longest gap between chunks | 2048, 1738 ms | 528, 563 ms |

`long-burst`, 8 prompts of about 2,450 tokens at once, two runs each:

| Measure | Before | After |
|---|---|---|
| total tok/s | 8.1, 8.1 | 7.8, 8.1 |
| median time to first token | 27.4, 27.2 s | 30.8, 29.7 s |
| longest time to first token | 56.0, 55.5 s | 62.8, 61.1 s |
| longest gap between chunks | 1587, 2713 ms | 907, 815 ms |
| median gap between chunks | 59, 59 ms | 399, 395 ms |
| most freed memory kept by MLX | 9.6, 9.0 GB | 1.1, 1.1 GB |

What I read from this:

- The longest stops are about half as long or shorter, and the total speed is about the same.
- It is not free. In a burst of long prompts the last user waits about 10% longer for the first token, and the stop is spread out: short waits on most tokens instead of a few long ones.
- One user alone is not affected: with nobody writing, the chunk is still 512.
- At 8 users the old code reached 107 and 128 tok/s here and 157.6 on 15 December. The Mac was busier here, so numbers from different days should not be mixed.

`make join-pause` checks one case on its own: one user is writing and a second one joins, first with a short prompt, then with one of about 1,300 tokens. I ran the old code and then the new code on 27 December, on AC power with a load average of 2 to 3. Each number is the median of three joins:

| Second user's prompt | Measure | Before | After |
|---|---|---|---|
| short | longest stop for the first user | 237 ms | 241 ms |
| short | second user's time to first token | 277 ms | 272 ms |
| about 1,300 tokens | longest stop for the first user | 1385 ms | 376 ms |
| about 1,300 tokens | second user's time to first token | 3639 ms | 3853 ms |

The usual gap between tokens was 21 to 23 ms in all four. So the change helps when the new prompt is long, and the user who sends it waits about 6% longer.

## 5. The three servers in turns

```sh
make compare-servers
```

On 15 December the three servers ran one after the other, so the last one had the warmest Mac. This script repeats the `distinct` test with the servers in turns: three rounds, and each server runs first once, second once and last once.

- Before every run it rests for 20 seconds and then waits until macOS reports its normal heat level, 0 (`notifyutil -g com.apple.system.thermalpressurelevel`). The level after the run is in the file.
- All servers get the same questions, and no server gets a question twice.
- It starts only on AC power, at heat level 0, with a load average below 3 and no program that uses more than half a core.
- It starts no round that would take it past 45 minutes, and it keeps the finished rounds when a later one fails.

The files have the same format and go to `bench/results/in-turns/`.

## 6. Prefix cache check

```sh
make prefix-check
```

Clears the cache, sends a request with a long system prompt cold, then warm 4 times, and prints cold TTFT, median warm TTFT, the ratio, and whether cold and warm answers are identical text.

Result of 15 December 2026 (`bench/results/prefix-check-20261215-053950.json`): 806 prompt tokens, cold TTFT 2396.6 ms, median of 4 warm requests 117.0 ms, answers identical.

## 7. Tokenizer thread check

`scripts/tokenizer_thread_check.py` encodes 64 prompts 30 times each from 8 threads and compares every result with the single-threaded one: 15,360 encodes, 0 errors, 0 mismatches (`bench/results/tokenizer-thread-check.json`). It is why tokenizing can run in a worker thread ([D14](DECISIONS.md#d14-cheap-checks-before-tokenizing)). It checks correctness, not speed.

## 8. UI and recorded demo

```sh
cd frontend && npm test
```

37 test files, 210 tests (Vitest and Testing Library). They cover the SSE parser behind `streamChat` (a frame split mid-line, CRLF line endings, an error frame, `[DONE]` with finish reason and usage, a stream that closes before `[DONE]`), the stats poller, the lanes and the numbers that are computed from a recording, the player, the panel with the load test results and the error states. CI runs them after building the UI and the demo.

`make record-demo` checks a new recording twice. The script stops when a request failed or the batch or the queue was never full. Then a UI test reads the three files as the page does: the same load on the same machine in both runs, and every question answered.

The Checks page holds live checks that call the real server.
