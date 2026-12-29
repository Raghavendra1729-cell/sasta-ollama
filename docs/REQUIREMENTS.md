# Requirements

## The problem

The first version served one request at a time with its own response format. A second user waited for the first to finish, and past a queue of 4 got 429. Only my own UI could talk to it, and nothing measured how it behaved with several users.

I wanted a server that answers several users at once on one Apple GPU, speaks the OpenAI chat completions format, so that any client and my gateway can use it, and has a load test that anyone can run again.

## What it must do

| It must | Checked by |
|---|---|
| Write tokens for several requests in one forward pass. A request can join and leave while the others are writing | `test_scheduler.py`, `gpu/test_batching_real.py` |
| Give the same tokens alone and in a batch at temperature 0, and explain every difference | [TESTING.md](TESTING.md#5-does-batching-change-the-answers) |
| Reach at least 2 times the total speed of one request at a time with 8 users. Measured: 3.7 times, 156.6 tok/s against 42.5 | [TESTING.md](TESTING.md#3-load-test) |
| Work with the official `openai` client, with and without `stream` | `test_openai_client.py`, `gpu/test_openai_real.py` |
| Let each request have its own sampling settings, stop strings and length | `test_sampler.py`, `test_stops.py` |
| Refuse what does not fit with a quick 429, and keep the memory bounded ([D7](DECISIONS.md#d7-limits-wait-for-a-slot-429-for-a-full-queue)) | `test_scheduler.py`, `test_api.py` |
| Show the batch live, and the tokens with their probabilities | Load page, Playground |

## Limits

- One model at a time, on Apple Silicon with MLX. My Mac is an M2 with 16 GB that I also use for other work, so my load tests have at most 8 users.
- Text chat only. Tools, JSON mode, `n` above 1 and logprobs get a 400 and not a silently wrong answer ([D9](DECISIONS.md#d9-refuse-what-i-do-not-implement)).
- Rate limits per client belong to the gateway ([D13](DECISIONS.md#d13-limits-only-protect-this-mac-rate-limiting-belongs-to-the-gateway)).
