# Requirements

## Problem

The first version served one request at a time with its own response format. A second user waited for the first to finish, and past a queue of 4 got 429. Only my own UI could talk to it, and nothing measured how it behaved with several users.

I want it to serve several users at once on one Apple GPU, speak the OpenAI chat completions format so any client (and my gateway project) can use it, and back its numbers with a load test anyone can rerun.

## Users

| User | What they want |
|---|---|
| My gateway project | A free local provider in OpenAI format, a fast health check, request ids passed through |
| Any OpenAI client | Works by changing only the base URL |
| Me, studying inference | See tokens, probabilities and the batch live |
| Someone reading the repo | Rerun the tests and the load test and get comparable numbers |

## Functional requirements

| ID | Requirement | Where it is checked |
|---|---|---|
| F1 | Generate for several requests in the same forward pass | `test_scheduler.py`, GPU tests |
| F2 | A request can join while others are generating | join tests (CPU and GPU) |
| F3 | A request can leave (finished or cancelled) without disturbing the others | leave and cancel tests |
| F4 | Per-request sampling settings, stop strings and token cap | mixed sampling and stop tests |
| F5 | Prefix KV cache keeps working with batching | prefix cache tests |
| F6 | Batch and queue are bounded; extra requests get 429 | limit tests, API tests |
| F7 | OpenAI-compatible `/v1/chat/completions` (stream and non-stream) and `/v1/models`, with `usage` | `test_openai_client.py`, `gpu/test_openai_real.py` |
| F8 | `/health` never waits for the GPU | by design: it reads a few counters under a short lock (DESIGN.md); I have not timed it under load |
| F9 | Live stats: active, waiting, total tokens/sec, memory | `/v1/stats`; the UI header shows tokens/sec and slots, the Load page shows memory |
| F10 | Optional per-token debug data: top-5 candidates and timing | API tests |
| F11 | A load test script that works against any OpenAI-format server | `scripts/loadtest.py` |
| F12 | A UI view that shows the batch filling and emptying | Load page |
| F13 | Optional shared secret | API tests |
| F14 | A switch back to one-at-a-time mode for comparison | `BATCHING=off` |

## Non-functional requirements

| ID | Requirement | Target |
|---|---|---|
| N1 | Correctness at temperature 0 | Same tokens alone and in a batch; any difference measured and explained |
| N2 | Total tokens/sec at 8 users against one-at-a-time mode | at least 2x. Measured 157.6 against 30.0 tok/s, 5.3x (`sasta-batching-on-distinct-20261215-051416.json`, `sasta-batching-off-distinct-20261215-052446.json`) |
| N3 | Overflow response | 429 quickly, never a 5xx |
| N4 | Memory on a 16 GB Mac | bounded batch, queue, context and prefix cache, so KV memory has a fixed worst case (DECISIONS.md D7) |
| N5 | Stability | a soak run under load without a crash or memory growth. Not done with the current method (TESTING.md) |
| N6 | Reproducibility | one command reruns the load test |
| N7 | CI | tests that need no weights run on every push |

## Out of scope

- Hosting it anywhere. It runs on my Mac.
- More than one model at once.
- Tool calling, JSON mode, `n > 1`, logprobs in the OpenAI format. Requests that ask for them get a 400 instead of a silently wrong answer.
- Per-client rate limiting (the gateway does that, see DECISIONS.md D13).
- Fair scheduling between long and short requests.

## Constraints

- Apple Silicon and MLX only; an M2 with 16 GB.
- My own batching code: no copying from mlx-lm, vLLM, nano-vllm or llama.cpp.
- The Mac is shared with other work, so GPU tests and load tests are kept small: at most 8 concurrent clients.

## Accepted when

1. Eight clients stream at once.
2. The same-answer test passes or its difference is written up.
3. Join, leave and cancel tests pass.
4. The official `openai` client test passes, stream and non-stream.
5. The load test tables are in the README with the commands in TESTING.md and the raw results in `bench/results/`.
6. The Load page shows the batch live.
7. CI runs lint, the CPU tests, the UI build and tests, and dependency audits.
