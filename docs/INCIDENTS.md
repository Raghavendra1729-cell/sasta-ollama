# Incidents

Real problems I hit while building, what I saw, what caused it, and the fix.

## A sanity test failed on a correct engine

**Seen.** The 20-prompt sanity set failed on "What is 123 + 77? Answer with just the number." The answer was "100", both alone and in a batch.

**Cause.** Not the engine. A plain `mlx_lm.generate` call with the same prompt also answers "100" at temperature 0. The 3B 4-bit model simply gets that sum wrong.

**Fix.** Replaced the prompt with "What is 120 + 80?", which the model answers correctly. The sanity set checks that batching does not turn right answers into nonsense, so every prompt in it has to be one the model gets right when run alone.

## Load test numbers jumped around between runs

**Seen.** My first load test runs gave a single user far fewer tokens per second than the old one-request server had, and the same decode step took very different times in runs a few minutes apart.

**Cause.** The Mac was busy with other work at the same time: another project's indexing job, a Docker VM and a browser. On Apple Silicon the CPU and GPU share memory bandwidth, and decode is bandwidth-bound, so the GPU slowed down. A plain mlx-lm decode loop with none of my code slowed down the same way.

**Fix.** The load test runs each level three times and reports the median run with the min-max spread, and the numbers I publish come from runs on AC power with nothing else running (TESTING.md). I did not keep those first runs, so there are no numbers for them here.

## The same load was much slower through HTTP than in-process

**Seen.** 24 requests at 8 concurrent users, driven in-process with the callers blocked on `threading.Event`, finished far faster than the same 24 requests sent through the HTTP server by the load test.

**Cause.** The Python GIL. The GPU thread releases and re-takes the GIL on every MLX sync (`mx.eval`, `.item()`, `.tolist()`), and it did one `.item()` per row per step for sampling. Meanwhile the asyncio thread was busy formatting SSE chunks and creating a `wait_for` task per event. With the default 5 ms switch interval, each time the GPU thread wanted the GIL back it could wait behind the event loop. A quick 8-user try with a shorter switch interval was clearly faster. It was one unsaved run each way on battery, so I only take the direction from it.

**Fix.** At the time: greedy rows picked with one `argmax` per step, the route draining every queued event at once, and a 1 ms switch interval (DECISIONS.md D15). That only fixed greedy rows; a request at the default temperature still paid a sort and a `.item()` per row per step until the whole batch was sampled in one graph with one sync per step (D5). I have no saved before-and-after measurement of either change.

## The first scheduler had bugs on paths my tests did not reach

**Seen.** Reading the first version of the scheduler again turned up: a request submitted after shutdown would hang forever, a request cancelled during its last prefill chunk was still copied into the batch, the tokens-per-second window grew without bound if nobody polled the stats, a memory-limit stall could block the queue forever when the batch was empty, and the loop slept 50 ms before admitting the next queued request.

**Cause.** Each was a path my tests did not cover: shutdown races, cancel timing at a chunk boundary, and long-running behaviour.

**Fix.** Each got a CPU test that failed on the old code, then the fix (commits "fix(batch): ..." and "fix(scheduler): ..."). (The memory limit itself was later removed, DECISIONS.md D7.)

## Batching off got slower at 8 users

**Seen.** With batching off every request runs alone, so total tokens/sec should be the same at every user count. In the load test it was 43.8, 43.4 and 43.0 tok/s for 1, 2 and 4 users, then 30.0 at 8 users, with runs of 22.7, 30.0 and 30.1 (`sasta-batching-off-distinct-20261215-052446.json`). Per-request speed fell from 47.2 to 33.3 tok/s.

**Cause.** Not known. This Mac is a fanless MacBook Air and the 8-user level comes last, so heat is my guess, but I did not read the chip temperature and I have no run of that level alone after a rest. In an earlier version of the load test I saw the same pattern and, after resting the machine, a faster 8-user run; those files are deleted (see the next entry) and I do not rely on them.

**Fix.** None. The README table shows the run as measured and gives the 4-user number next to it for a fairer ratio.

## My load test flattered the other server

**Seen.** In the first load test, `mlx_lm.server`'s time to first token dropped on repeated prompts while mine stayed the same for the same prompt in every run.

**Cause.** Every user in that load test sent the same first three prompts. `mlx_lm.server` keeps the KV cache of whole conversations, so repeats were served from it; my server only caches the system prompt and read the rest every time. Its usage count also includes the final stop token, which mine does not, so it got one extra token per answer.

**Fix.** Every request in a run now uses a different question from `bench/questions.txt`, `mlx_lm.server` runs with its prompt cache off for those runs, and both servers' tokens are counted the same way, by encoding the returned text with the model's tokenizer (TESTING.md). I deleted all results from the first method and reran everything.

## A join test flipped one token

**Seen.** After the decode loop was pipelined, the real-model test where a request joins after 20 tokens failed: the joining request differed from its solo run at step 11.

**Cause.** The solo run's top two logits at that step were 0.0156 apart, one float16 step at that size. Joining a batch adds left padding, which changes the order of additions in attention, so the result can round either way. I checked the code from before the change by joining after 21 and 22 tokens instead of 20: it flipped there too. The test had passed only because the join landed on a step where the rounding happened to agree.

**Fix.** The test allows a difference only when the batch picked the solo run's runner-up and the gap was at most 0.05, and prints where it happened (DECISIONS.md D11). Every other difference still fails.

## Freed memory grew to 9 GB in a burst of long prompts

**Seen.** With 8 prompts of about 2,300 tokens at once, the running answers stopped for 1.6 and 2.7 s in two runs, and longer in some earlier ones. `cache_memory_gb` in `/v1/stats` went up to 9.0 and 9.6 GB on a 16 GB Mac, next to about 3 GB of active memory, and it stayed there after the burst.

**Cause.** MLX keeps freed arrays so it can reuse them. While a prompt is read the KV arrays grow in steps, so each freed array has a size the next step cannot use, and the pool only gets bigger. I cleared it every 256 decode steps, which does not help while prompts are being read. I think a pool this big also explains the longest stops I saw earlier, because the Mac may start to swap, but I did not prove that.

**Fix.** MLX's own limit for the pool, `mx.set_cache_limit`, set to 1 GB when the model loads, instead of my clearing. The peak in the same burst is now 1.1 GB. I first tried 256 MB, but a single long prompt then took 6.9 to 8.7 s to its first token, against 6.7 to 7.2 s before; with 1 GB it took 6.8 s. That is 2 to 4 requests each, not a careful benchmark. The stops themselves got shorter because of a second change, smaller prompt chunks while others are writing (DECISIONS.md D2). Numbers for both are in TESTING.md.
