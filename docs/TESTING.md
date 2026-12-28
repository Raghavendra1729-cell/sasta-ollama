# Testing

## 1. CPU tests (no model, run in CI)

```sh
make test
```

These run the real `Batch`, `Engine`, `BatchScheduler` and API on top of a fake model (`backend/tests/fakes.py`). The fake uses my batch cache the way mlx-lm's Qwen2 does, and each position adds up every column that the mask lets it see. So a mixed-up row, a wrong position or a wrong mask changes the output. I checked this by breaking the mask and the padding on purpose and watching the tests go red.

| File | What it checks |
|---|---|
| `test_batch.py` | The batch cache: left padding, a position per row, the mask, adding and removing rows, trimming padding that all rows share |
| `test_scheduler.py` | The loop: the same tokens alone and in a batch, rows that join, leave or are cancelled at any point, prefill in groups and in chunks, limits, failures, shutdown |
| `test_api.py` | The HTTP side: OpenAI format, a 400 for every field I do not implement, 429 and size limits before tokenizing, the shared secret, 503 while loading, a client that leaves |
| `test_openai_client.py` | The official `openai` Python client against the app on a real port |
| `test_sampler.py`, `test_stops.py`, `test_prefix_cache.py`, `test_config_and_schema.py`, `test_logging.py` | One part each: choosing tokens, stop strings, the prefix cache, settings and request format, logs |
| `test_monitoring.py` | Every metric name in the Grafana dashboard and the alerts is exported |
| `test_*_script.py`, `test_quiet_mac.py` | The scripts that measure, against servers that answer at once, and that they do not start on battery or on a busy or warm Mac |
| `test_readme_numbers.py` | The tables, the chart and the numbers in the README are the ones from the result files |

The tests never read `.env`, so my own settings do not change the result.

Result on my Mac (29 December 2026): 302 passed, 12 deselected (the real-model tests) in 23 s.

## 2. Real-model tests (run locally)

```sh
make test-gpu
```

These load `mlx-community/Qwen2.5-3B-Instruct-4bit` and run at temperature 0. In each of these cases a request has to give the same tokens as alone:

- 8 prompts run in one batch.
- A request joins when another one has 20 tokens.
- The middle one of three rows stops after 5 tokens, or is cancelled after 8.
- The row next to it is sampled at temperature 1.2.
- Two requests share a cached system prompt.
- A long prompt is read in small chunks while another row is writing.

One thing is allowed, a flip between two tokens that are almost equally likely ([D11](DECISIONS.md#d11-what-same-answer-means)), and the test prints where it was. The tests also check that the rows ran together.

Three more tests: a request alone gives the same tokens as a plain mlx-lm loop without my batch code, 20 sanity prompts (sums, capitals, repeat a word) get the expected answer alone and in batches of 8, and the `openai` client gets the same text with and without `stream`.

Result (29 December 2026): 12 passed in 53 s.

## 3. Load test

```sh
make compare-servers                        # the table in the README, about 30 minutes

make start                                  # or one scenario against a running server
make loadtest ARGS="--scenario shared-system"

.venv/bin/mlx_lm.server --model mlx-community/Qwen2.5-3B-Instruct-4bit --port 8080
make loadtest ARGS="--scenario shared-system --url http://127.0.0.1:8080/v1 --label mlx-lm-server-shared-system"

make loadtest-compare                       # one table from every file in bench/results/
```

When `SHARED_SECRET` is set, export it in the shell first. The scripts send it as `X-Shared-Secret`.

### Method

`scripts/loadtest.py` plays 1, 2, 4 and 8 users in a closed loop: each user sends 3 streamed requests one after the other, with `max_tokens` 128 and temperature 0. One warm-up request is thrown away. Each number of users runs 3 times, and the tables show the run with the middle total speed.

- **Every request gets its own question** from `bench/questions.txt` (240 lines), so a server cannot answer from a cache of a repeated prompt.
- **Scenarios.** `distinct` (the default) has no system prompt. `shared-system` puts the same 200-token system prompt in front of every question, which is the case my prefix cache is for. `long-burst` sends 5, then 8, requests of about 2,450 tokens at once, one per user, with `max_tokens` 64. It shows how long the last of a burst waits for its first token and how long running rows pause.
- **The other server's prompt cache.** `mlx_lm.server` keeps the last 10 conversations by default. `distinct` runs it with `--prompt-cache-size 0`, which keeps nothing. `shared-system` runs it with the default, since reusing a shared prefix is fair there. I checked this in the source of mlx-lm 0.32.2.
- **Counting tokens.** Both servers' answers are counted by encoding the returned text with the model's tokenizer, because `mlx_lm.server` counts the final stop token in its `usage` and mine does not.
- **Failed requests** are counted as errors and left out of the times and speeds.
- **Percentiles.** The files have a p95 only from 20 requests on and a p99 only from 100 on.

### 29 December 2026: the servers in turns

This is the table in the README. My Mac has no fan and gets slower when it is warm, so the three servers took turns:

- There were three rounds with the same questions for all servers, and each server ran first once, second once and last once.
- Before every run the script rests for 20 seconds and then waits until macOS reports its normal heat level, 0 (`notifyutil -g com.apple.system.thermalpressurelevel`).
- It starts only on AC power, with a load average below 3 and no program that uses more than half a core.

| Users | Measure | Batching on | Batching off | `mlx_lm.server` |
|---|---|---|---|---|
| 1 | total tok/s, slowest to fastest run | 40.2 to 41.7 | 41.3 to 44.3 | 34.3 to 37.9 |
| 1 | median and longest gap between tokens | 22.1, 56 ms | 21.7, 53 ms | 24.5, 50 ms |
| 4 | total tok/s, slowest to fastest run | 94.1 to 95.6 | 40.2 to 42.0 | 85.7 to 89.3 |
| 4 | median and longest gap between tokens | 35.1, 412 ms | 21.8, 46 ms | 39.5, 82 ms |
| 8 | total tok/s, slowest to fastest run | 152.4 to 156.8 | 36.1 to 42.1 | 125.0 to 137.4 |
| 8 | median and longest gap between tokens | 37.5, 417 ms | 22.1, 63 ms | 42.7, 1436 ms |

- **Refused requests.** With 8 users `mlx_lm.server` refused 2, 2 and 1 of the 24 requests (`ConnectError`), always the first request of a user, when all 8 connect at the same moment. It uses Python's `ThreadingHTTPServer`, whose queue for new connections holds 5. A user whose first request is refused sends only 2, so the batch is smaller at the end and the total speed drops. That is why the README also gives the time between two tokens.
- **Heat.** A run with batching off and 8 users takes more than 70 seconds, and after each of the three the Mac was at heat level 2. So I compare batching with the best number of batching off, 42.5 tok/s. All other runs ended at level 0 or 1.

Files: [batching on](../bench/results/sasta-batching-on-distinct-20261229-041510.json), [batching off](../bench/results/sasta-batching-off-distinct-20261229-041510.json), [mlx_lm.server](../bench/results/mlx-lm-server-distinct-20261229-041510.json).

### 15 December 2026: one server after the other

My earlier test, before the two engine changes in section 4, on AC power with nothing else running:

| Users | My server, batching on | My server, batching off | `mlx_lm.server`, same model file |
|---|---|---|---|
| 1 | 43.6 (228 ms) | 43.8 (228 ms) | 38.1 (249 ms) |
| 2 | 58.8 (411 ms) | 43.4 (3.1 s) | 53.6 (426 ms) |
| 4 | 96.5 (635 ms) | 43.0 (9.1 s) | 86.8 (786 ms) |
| 8 | 157.6 (1.5 s) | 30.0 (30.0 s) | 90.7 (3.1 s) |

The 30.0 and the 90.7 are too low, because the Mac was probably warm by then ([INCIDENTS.md](INCIDENTS.md#my-load-test-flattered-my-own-server)).

Files: [batching on](../bench/results/sasta-batching-on-distinct-20261215-051416.json), [batching off](../bench/results/sasta-batching-off-distinct-20261215-052446.json), [mlx_lm.server](../bench/results/mlx-lm-server-distinct-20261215-054519.json).

**`shared-system`**, total tok/s with the median time to first token in brackets, `mlx_lm.server` with its default prompt cache:

| Users | My server | `mlx_lm.server` |
|---|---|---|
| 1 | 39.8 (147 ms) | 36.0 (173 ms) |
| 2 | 46.8 (275 ms) | 42.3 (402 ms) |
| 4 | 68.7 (304 ms) | 60.0 (385 ms) |
| 8 | 113.8 (323 ms) | 99.6 (570 ms) |

With 8 users `mlx_lm.server` refused 1 or 2 of the 24 requests in each run here too. Files: [my server](../bench/results/sasta-batching-on-shared-system-20261215-053152.json), [mlx_lm.server](../bench/results/mlx-lm-server-shared-system-20261215-054836.json).

**`long-burst`**. The script then put the system prompt in front of these prompts too, and only my server had it cached, so my server could skip up to 7.8% of each prompt. Now it sends the system prompt only in `shared-system`.

| Measure | 5 users, mine | 5 users, `mlx_lm.server` | 8 users, mine | 8 users, `mlx_lm.server` |
|---|---|---|---|---|
| total tok/s | 7.8 | 7.3 | 5.4 | 6.5 |
| median time to first token | 20.5 s | 37.6 s | 44.2 s | 54.1 s |
| longest time to first token | 34.6 s | 37.6 s | 85.3 s | 54.1 s |
| longest gap between chunks | 1480 ms | 74 ms | 2570 ms | 92 ms |

My longest gap in any of these runs was 7084 ms (8 users, run 2). `mlx_lm.server` refused 3 of its 24 requests at 8 users, and they are left out of its numbers. Files: [my server](../bench/results/sasta-batching-on-long-burst-20261215-053859.json), [mlx_lm.server](../bench/results/mlx-lm-server-long-burst-20261215-084206.json).

## 4. Before and after two engine changes

In December I changed two things: a prompt is read 128 tokens at a time, not 512, while others are writing ([D2](DECISIONS.md#d2-prefill-requests-that-arrive-together-share-one-forward-pass)), and MLX's pool of freed arrays is capped at 1 GB ([INCIDENTS.md](INCIDENTS.md#freed-memory-grew-to-9-gb-in-a-burst-of-long-prompts)). I ran the old and the new code with the same script on AC power on 26 and 27 December, one run each in the order new, old, old, new, with a rest before each.

The Mac was not empty (Docker and other apps were open, load average 2 to 4), so I only compare these runs with each other. With 8 users the old code reached 107 and 128 tok/s here, and 157.6 on 15 December. Files: `bench/results/changes/`.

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

- The longest stops are about half as long or shorter, and the total speed is about the same.
- It has a cost. In a burst of long prompts the last user waits about 10% longer for the first token, and most gaps are now about 400 ms, where before most were short and a few took seconds.

`make join-pause` checks one case on its own: one user is writing and a second one joins, first with a short prompt, then with one of about 1,300 tokens. I ran the old code and then the new code on 27 December, on AC power with a load average of 2 to 3. Each number is the median of three joins:

| Second user's prompt | Measure | Before | After |
|---|---|---|---|
| short | longest stop for the first user | 237 ms | 241 ms |
| short | second user's time to first token | 277 ms | 272 ms |
| about 1,300 tokens | longest stop for the first user | 1385 ms | 376 ms |
| about 1,300 tokens | second user's time to first token | 3639 ms | 3853 ms |

The usual gap between tokens was 21 to 23 ms in all four. So the change helps when the new prompt is long, and the user who sends it waits about 6% longer.

## 5. Does batching change the answers?

```sh
make same-answers
```

The script asks 48 questions from `bench/questions.txt` at temperature 0, with at most 128 tokens each: once with batching off, one at a time, and once with batching on and 8 users at the same time. Then it compares the answers token by token, and for each one that differs it writes down where the two part and how likely the model found the two tokens there.

Result of 29 December 2026 (`bench/results/same-answers-20261229-042844.json`): 41 of 48 answers are the same. The other 7 part where the two tokens were at most 0.8 percentage points apart, and go on with different words from there ([D11](DECISIONS.md#d11-what-same-answer-means) says why).

## 6. Prefix cache check

```sh
make prefix-check
```

This clears the cache, sends a request with a long system prompt once cold and 4 times warm, and compares the time to first token and the text of the answers.

Result of 15 December 2026 (`bench/results/prefix-check-20261215-053950.json`): 806 prompt tokens, 2396.6 ms cold, 117.0 ms warm (median of 4), and all answers identical.

## 7. Tokenizer thread check

`scripts/tokenizer_thread_check.py` encodes 64 prompts 30 times each from 8 threads and compares every result with the single-threaded one: 15,360 encodes, 0 errors, 0 mismatches (`bench/results/tokenizer-thread-check.json`). It is why tokenizing can run in a worker thread ([D14](DECISIONS.md#d14-cheap-checks-before-tokenizing)).

## 8. UI and recorded demo

```sh
cd frontend && npm test
```

37 test files, 209 tests on 29 December 2026 (Vitest and Testing Library). They cover the code that reads the stream (a frame that is split in the middle of a line, an error frame, a stream that closes before `[DONE]`), the polling, the lanes, the player of the recorded run, the panel with the load test results and the error states. CI runs them after building the UI and the demo.

After a new recording, `make record-demo` runs a UI test that reads the three files as the page does: the same load on the same machine in both runs, every question answered, and no name of a person or a computer in them.
