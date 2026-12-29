# Incidents

Real problems I hit while building: what I saw, what caused it, and the fix.

## A sanity test failed on a correct engine

**Seen.** One of the 20 sanity prompts failed: "What is 123 + 77? Answer with just the number." The answer was "100", both alone and in a batch.

**Cause.** The model. A plain `mlx_lm.generate` call with the same prompt also answers "100" at temperature 0.

**Fix.** I replaced the prompt with "What is 120 + 80?", which the model gets right. The sanity set checks that batching does not break right answers, so it can only have prompts that the model gets right alone.

## Load test numbers jumped around between runs

**Seen.** In my first load tests a single user got far fewer tokens per second than with my old one-request server, and the same decode step took very different times in runs a few minutes apart.

**Cause.** The Mac was busy with another project's indexing job, a Docker VM and a browser. On Apple Silicon the CPU and GPU share the memory bandwidth, and decoding needs most of it. A plain mlx-lm decode loop with none of my code slowed down the same way.

**Fix.** The load test runs everything three times and shows the middle run, and `make compare-servers` does not start on a busy Mac ([TESTING.md](TESTING.md#3-load-test)).

## The same load was much slower through HTTP than in-process

**Seen.** 24 requests from 8 users finished far faster when a script called the scheduler directly than through the HTTP server.

**Cause.** The Python GIL, which lets only one thread run at a time. The GPU thread gave it up and took it back for every row in every step, to sample its token. Meanwhile the event loop was busy formatting SSE chunks, and with the default switch interval of 5 ms the GPU thread could wait behind it every time.

**Fix.** The route sends all queued events at once, the switch interval is 1 ms ([D15](DECISIONS.md#d15-a-1-ms-gil-switch-interval)), and the tokens of the whole batch are read once per step ([D5](DECISIONS.md#d5-one-sampling-graph-for-the-whole-batch)).

## The first scheduler had bugs on paths my tests did not reach

**Seen.** I read the first version of the scheduler again and found five bugs:

- A request submitted after shutdown would hang forever.
- A request cancelled during its last prefill chunk was still copied into the batch.
- The tokens-per-second window grew without bound if nobody polled the stats.
- The memory limit could block the queue forever when the batch was empty.
- The loop slept 50 ms before it admitted the next queued request.

**Cause.** My tests did not cover shutdown, a cancel at the end of a chunk, or a server that runs for a long time.

**Fix.** Each got a CPU test that failed on the old code, then the fix. I later removed the memory limit ([D7](DECISIONS.md#d7-limits-wait-for-a-slot-429-for-a-full-queue)).

## My load test flattered the other server

**Seen.** In the first load test, `mlx_lm.server`'s time to first token dropped on repeated prompts, while mine stayed the same.

**Cause.** Every user sent the same first three prompts. `mlx_lm.server` keeps the KV cache of whole conversations, so repeats were served from it, while my server only caches the system prompt. It also counts the final stop token, which mine does not, so it got one extra token per answer.

**Fix.** Every request now has its own question, `mlx_lm.server` runs with its prompt cache off for those runs, and I count both servers' tokens the same way ([TESTING.md](TESTING.md#method)). I deleted all results of the first method and ran everything again.

## My load test flattered my own server

**Seen.** On 15 December my server reached 157.6 tokens per second with 8 users and `mlx_lm.server` 90.7. That is 1.7 times as fast, but with 1 to 4 users it was only 10 to 14% faster. In the same test the median gap between tokens with batching off grew from 21 ms at 4 users to 30 ms at 8, for the same work.

**Cause.** The servers ran one after the other and `mlx_lm.server` came last, on a laptop without a fan. The Mac was probably warm by then, but I did not record the heat.

**Fix.** `make compare-servers` lets the servers take turns, and before every run it waits until macOS reports its normal heat level. `mlx_lm.server` then reached 130.2 with 8 users ([TESTING.md](TESTING.md#29-december-2026-the-servers-in-turns)).

## A join test flipped one token

**Seen.** After I made the decode loop run one step ahead, a real-model test failed: a request that joined after 20 tokens got another token at step 11 than in its solo run.

**Cause.** The top two scores were 0.0156 apart at that step, one float16 step at that size, so the rounding decides which token wins ([D11](DECISIONS.md#d11-what-same-answer-means)). The code from before the change flipped too when I let the request join after 21 and 22 tokens. The test had passed only because with 20 the rounding agreed.

**Fix.** The test allows a difference only when the batch picked the solo run's second token and the gap was at most 0.05, and it prints where. Every other difference still fails.

## Freed memory grew to 9 GB in a burst of long prompts

**Seen.** With 8 prompts of about 2,450 tokens at once, the running answers stopped for 1.6 and 2.7 s in two runs. `/v1/stats` showed up to 9.0 and 9.6 GB of freed memory on a 16 GB Mac, next to about 3 GB of active memory, and it stayed there after the burst.

**Cause.** MLX keeps freed arrays so it can reuse them. While a prompt is read the KV arrays grow, so each freed array is too small for the next step, and the pool only gets bigger. I cleared it every 256 decode steps, which does not help while prompts are being read.

**Fix.** MLX's own limit for the pool, `mx.set_cache_limit`, set to 1 GB when the model loads. The peak in the same burst is now 1.1 GB. I first tried 256 MB, but a single long prompt then took 6.9 to 8.7 s to its first token, against 6.7 to 7.2 s before; with 1 GB it took 6.8 s. That was a quick try with 2 to 4 requests each, and I did not keep the files.

The stops got shorter too, but very likely because of a second change, smaller prompt chunks while others are writing ([D2](DECISIONS.md#d2-prefill-requests-that-arrive-together-share-one-forward-pass)). I measured both together ([TESTING.md](TESTING.md#4-before-and-after-two-engine-changes)).

## The prefix cache held more memory than it counted

**Seen.** With 8 cached system prompts of 30 tokens, each stored from a group of 8 requests, `memory_mb` said 8.4 MB while MLX held 576 MB. The cache's limit is 512 MB, so it never noticed.

**Cause.** For a group, the system prompt's part was cut out of the shared cache with a slice. In MLX a slice is a view, so every entry kept the arrays of all 8 requests alive, and only the slice was counted.

**Fix.** The prefix cache makes its own copy of what it stores. The same check now holds 8.4 MB, and a CPU test compares the memory MLX holds with what the cache reports.
