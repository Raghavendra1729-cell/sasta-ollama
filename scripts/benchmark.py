"""
Reproducible end-to-end benchmark suite for Sasta Ollama.

Run while the server is up (`make run`):
    make bench
    # or:
    source .venv/bin/activate && python scripts/benchmark.py
"""

import asyncio
import json
import os
import statistics
import time

import httpx

BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:8000")

MEDIUM_SYSTEM_PROMPT = (
    "You are a senior distributed systems and ML inference engineer. "
    "Always give concise, concrete, accurate answers. "
    + "Focus on latency, memory bandwidth, KV-cache management, and queueing tradeoffs. " * 25
)

LONG_SYSTEM_PROMPT = MEDIUM_SYSTEM_PROMPT + (
    "Explain prefill compute intensity, memory-bandwidth-bound autoregressive decode, "
    "quantization accuracy-speed tradeoffs, and HTTP 429 backpressure under traffic bursts. " * 25
)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 1)


async def run_benchmarks() -> None:
    async with httpx.AsyncClient(timeout=180.0) as client:
        health = (await client.get(f"{BASE_URL}/health")).json()
        print(
            f"Target: {BASE_URL} | Service: {health['service']} | "
            f"Model: {health['model']} | Load: {health['load_time_s']}s\n"
        )
        await client.post(f"{BASE_URL}/cache/clear")

        # 1. Prefix KV-Cache Speedup & Exact Numerical Equivalence (T=0.0)
        cache_rows = []
        for label, sys_prompt in (("~470 tok", MEDIUM_SYSTEM_PROMPT), ("~1.3k tok", LONG_SYSTEM_PROMPT)):
            same_payload = {
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": "Define TTFT in one clear sentence."},
                ],
                "max_tokens": 48,
                "temperature": 0.0,
                "use_prefix_cache": True,
            }
            r_cold = (await client.post(f"{BASE_URL}/v1/chat/completions", json=same_payload)).json()
            r_warm = (await client.post(f"{BASE_URL}/v1/chat/completions", json=same_payload)).json()
            r_followup = (
                await client.post(
                    f"{BASE_URL}/v1/chat/completions",
                    json={
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": "Define KV-cache in one clear sentence."},
                        ],
                        "max_tokens": 48,
                        "temperature": 0.0,
                        "use_prefix_cache": True,
                    },
                )
            ).json()

            s_cold = r_cold["stats"]
            s_warm = r_warm["stats"]
            exact_match = (
                r_cold["choices"][0]["message"]["content"]
                == r_warm["choices"][0]["message"]["content"]
            )
            clone_safe = bool(r_followup["stats"]["prefix_cache_hit"])
            speedup = round(s_cold["ttft_ms"] / max(s_warm["ttft_ms"], 1e-3), 2)
            cache_rows.append((label, s_cold, s_warm, speedup, exact_match, clone_safe))
            print(
                f"[1] Prefix Cache ({label}): "
                f"Cold={s_cold['ttft_ms']} ms ({s_cold['prompt_tokens']} tok) -> "
                f"Warm={s_warm['ttft_ms']} ms ({s_warm['cached_prefix_tokens']} skipped) | "
                f"{speedup}x faster | ExactMatch={'PASS' if exact_match else 'FAIL'} | "
                f"CloneSafe={'PASS' if clone_safe else 'FAIL'}"
            )

        # 2. Warm Latency, TPOT & p95 ITL Distribution (5 runs)
        ttfts: list[float] = []
        tpots: list[float] = []
        p95_itls: list[float] = []
        tpss: list[float] = []
        peak_mems: list[float] = []
        prompts = [
            "What is continuous batching in 1 sentence?",
            "Why is LLM decode memory-bandwidth bound?",
            "What does top-p sampling control?",
            "Why use a bounded queue in an inference server?",
            "What is 4-bit weight quantization?",
        ]
        for q in prompts:
            r = (
                await client.post(
                    f"{BASE_URL}/v1/chat/completions",
                    json={
                        "messages": [
                            {"role": "system", "content": MEDIUM_SYSTEM_PROMPT},
                            {"role": "user", "content": q},
                        ],
                        "max_tokens": 48,
                        "temperature": 0.2,
                        "use_prefix_cache": True,
                    },
                )
            ).json()
            st = r["stats"]
            ttfts.append(st["ttft_ms"])
            tpots.append(st.get("tpot_ms", 0.0))
            p95_itls.append(st.get("p95_itl_ms", 0.0))
            tpss.append(st["decode_tps"])
            peak_mems.append(st["peak_memory_gb"])

        p50_ttft = _percentile(ttfts, 50)
        p95_ttft = _percentile(ttfts, 95)
        avg_tpot = round(statistics.mean(tpots), 1)
        max_p95_itl = round(max(p95_itls), 1)
        avg_tps = round(statistics.mean(tpss), 1)
        max_peak_gb = round(max(peak_mems), 2)
        print(
            f"[2] Warm Latency (n={len(prompts)}): "
            f"p50 TTFT={p50_ttft} ms | p95 TTFT={p95_ttft} ms | "
            f"TPOT={avg_tpot} ms | p95 ITL={max_p95_itl} ms | "
            f"Decode={avg_tps} tok/s | Peak GPU={max_peak_gb} GB"
        )

        # 3. Sampling Math: Greedy Determinism (T=0.0) & Step-0 Softmax Flattening (T=1.2)
        sample_prompt = [{"role": "user", "content": "Write a creative metaphor for how KV-cache works."}]
        step0_greedy = 0.0
        step0_hot = 0.0
        g1_text = ""
        async with client.stream(
            "POST",
            f"{BASE_URL}/v1/chat/completions",
            json={"messages": sample_prompt, "max_tokens": 24, "temperature": 0.0, "stream": True},
        ) as resp:
            async for line in resp.aiter_lines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    data = json.loads(line[6:])
                    delta = data["choices"][0]["delta"].get("content")
                    if delta:
                        if not g1_text and data.get("top_candidates"):
                            step0_greedy = data["top_candidates"][0]["prob"]
                        g1_text += delta

        g2 = (
            await client.post(
                f"{BASE_URL}/v1/chat/completions",
                json={"messages": sample_prompt, "max_tokens": 24, "temperature": 0.0},
            )
        ).json()
        deterministic = g1_text == g2["choices"][0]["message"]["content"]

        hot_non_rank1 = 0
        hot_steps = 0
        async with client.stream(
            "POST",
            f"{BASE_URL}/v1/chat/completions",
            json={
                "messages": sample_prompt,
                "max_tokens": 24,
                "temperature": 1.2,
                "top_k": 40,
                "top_p": 0.95,
                "stream": True,
            },
        ) as resp:
            async for line in resp.aiter_lines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    data = json.loads(line[6:])
                    delta = data["choices"][0]["delta"].get("content")
                    cands = data.get("top_candidates") or []
                    if delta and cands:
                        if hot_steps == 0:
                            step0_hot = cands[0]["prob"]
                        hot_steps += 1
                        if cands[0]["token"] != delta:
                            hot_non_rank1 += 1
        softmax_flattened = step0_hot <= step0_greedy
        print(
            f"[3] Sampling Math:     Greedy={'PASS' if deterministic else 'FAIL'} | "
            f"Step-0 Top-1 {round(step0_greedy*100,1)}% -> {round(step0_hot*100,1)}% | "
            f"Non-#1 picks={hot_non_rank1}/{hot_steps}"
        )

        # 4. Multi-Turn Recall + Prefix Cache Isolation
        sys_msg = {"role": "system", "content": MEDIUM_SYSTEM_PROMPT}
        u1 = {"role": "user", "content": "Remember this exact verification code: BLUE-42. Reply with just OK."}
        t1 = (
            await client.post(
                f"{BASE_URL}/v1/chat/completions",
                json={"messages": [sys_msg, u1], "max_tokens": 16, "temperature": 0.0, "use_prefix_cache": True},
            )
        ).json()
        a1 = t1["choices"][0]["message"]["content"].strip() or "OK"
        t2 = (
            await client.post(
                f"{BASE_URL}/v1/chat/completions",
                json={
                    "messages": [
                        sys_msg,
                        u1,
                        {"role": "assistant", "content": a1},
                        {"role": "user", "content": "What exact verification code did I give you? Reply with only the code."},
                    ],
                    "max_tokens": 16,
                    "temperature": 0.0,
                    "use_prefix_cache": True,
                },
            )
        ).json()
        recalled = "BLUE-42" in t2["choices"][0]["message"]["content"].upper()
        t2_hit = bool(t2["stats"]["prefix_cache_hit"])
        print(
            f"[4] Multi-Turn Cache:  {'PASS' if (recalled and t2_hit) else 'FAIL'} "
            f"(CacheHIT={t2_hit}, Recalled={recalled}, TTFT={t2['stats']['ttft_ms']} ms)"
        )

        # 5. Decode Loop Bounds (max_tokens=12 length vs natural EOS stop)
        cap_res = (
            await client.post(
                f"{BASE_URL}/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "Count from 1 to 100 separated by commas."}],
                    "max_tokens": 12,
                    "temperature": 0.0,
                    "use_prefix_cache": False,
                },
            )
        ).json()
        eos_res = (
            await client.post(
                f"{BASE_URL}/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "Reply with only the single word YES."}],
                    "max_tokens": 64,
                    "temperature": 0.0,
                    "use_prefix_cache": False,
                },
            )
        ).json()
        bounds_ok = (
            cap_res["choices"][0]["finish_reason"] == "length"
            and cap_res["stats"]["decode_tokens"] == 12
            and eos_res["choices"][0]["finish_reason"] == "stop"
            and eos_res["stats"]["decode_tokens"] < 64
        )
        print(
            f"[5] Loop Bounds:       {'PASS' if bounds_ok else 'FAIL'} "
            f"(cap={cap_res['stats']['decode_tokens']}/12 {cap_res['choices'][0]['finish_reason']}, "
            f"eos={eos_res['stats']['decode_tokens']}/64 {eos_res['choices'][0]['finish_reason']})"
        )

        # 6. SSE First-Chunk Latency & Mid-Stream Disconnect Cancel
        t0 = time.perf_counter()
        first_chunk_ms = None
        cancelled_before = (await client.get(f"{BASE_URL}/metrics")).json()["scheduler"]["cancelled"]
        received_before_abort = 0
        async with client.stream(
            "POST",
            f"{BASE_URL}/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Write a 150-word explanation of transformers."}],
                "max_tokens": 200,
                "temperature": 0.4,
                "stream": True,
            },
        ) as resp:
            async for line in resp.aiter_lines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    data = json.loads(line[6:])
                    if data["choices"][0]["delta"].get("content"):
                        if first_chunk_ms is None:
                            first_chunk_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        received_before_abort += 1
                        if received_before_abort >= 8:
                            break
        await asyncio.sleep(0.5)
        cancelled_after = (await client.get(f"{BASE_URL}/metrics")).json()["scheduler"]["cancelled"]
        cancel_ok = cancelled_after > cancelled_before
        print(
            f"[6] SSE & Cancel:      {'PASS' if cancel_ok else 'FAIL'} "
            f"(first SSE chunk={first_chunk_ms} ms, aborted @ {received_before_abort} tok, "
            f"cancelled {cancelled_before} -> {cancelled_after})"
        )

        # 7. Resilience: 8x Concurrent Burst (429) & 422 Input Guard
        async def send_one(i: int) -> tuple[int, str | None, float]:
            s = time.perf_counter()
            resp = await client.post(
                f"{BASE_URL}/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": f"Write 3 facts about number {i}."}],
                    "max_tokens": 48,
                    "temperature": 0.5,
                },
            )
            return resp.status_code, resp.headers.get("Retry-After"), round((time.perf_counter() - s) * 1000.0, 1)

        burst = await asyncio.gather(*(send_one(i) for i in range(8)))
        codes = [c for c, _, _ in burst]
        shed_latencies = [ms for c, _, ms in burst if c == 429]
        retry_headers = [h for c, h, _ in burst if c == 429]
        ok_count = codes.count(200)
        rejected_count = codes.count(429)
        err_5xx = sum(1 for c in codes if c >= 500)

        bad_statuses = []
        for payload in (
            {"messages": [{"role": "user", "content": "   "}]},
            {"messages": [{"role": "admin", "content": "hi"}]},
            {"messages": [{"role": "user", "content": "hi"}], "temperature": 2.5},
        ):
            r = await client.post(f"{BASE_URL}/v1/chat/completions", json=payload)
            bad_statuses.append(r.status_code)
        guard_ok = all(code == 422 for code in bad_statuses)
        print(
            f"[7] Burst & 422 Guard: 200={ok_count}, 429={rejected_count} "
            f"(Retry-After={retry_headers[0] if retry_headers else 'none'}, "
            f"429 latency={shed_latencies} ms), 5xx={err_5xx}, 422 Guard={'PASS' if guard_ok else 'FAIL'}"
        )

        metrics = (await client.get(f"{BASE_URL}/metrics")).json()
        print("\n=== Markdown Benchmark Summary ===")
        print("| Benchmark | Measured Result |")
        print("| --- | --- |")
        for label, sc, sw, sp, em, cs in cache_rows:
            print(
                f"| Prefix Cache {label} (Cold -> Warm TTFT) | "
                f"**{sc['ttft_ms']} ms -> {sw['ttft_ms']} ms ({sp}x faster)** · "
                f"ExactMatch={'PASS' if em else 'FAIL'} · CloneSafe={'PASS' if cs else 'FAIL'} |"
            )
        print(f"| Warm TTFT (p50 / p95, n={len(prompts)}) | **{p50_ttft} ms / {p95_ttft} ms** |")
        print(f"| Decode Latency (TPOT / p95 ITL) | **{avg_tpot} ms / {max_p95_itl} ms** |")
        print(f"| Avg Decode Throughput & Peak GPU | **{avg_tps} tok/s** · **{max_peak_gb} GB** |")
        print(f"| Prefix KV-Cache Footprint | **{metrics['prefix_cache']['memory_mb']} MB** / {metrics['prefix_cache']['max_memory_mb']} MB |")
        print(f"| Sampling Math (Greedy T=0 / Step-0 T=1.2) | **{'PASS' if (deterministic and softmax_flattened) else 'FAIL'}** ({round(step0_greedy*100,1)}% -> {round(step0_hot*100,1)}%, {hot_non_rank1}/{hot_steps} non-#1) |")
        print(f"| Multi-Turn Recall + Cache HIT | **{'PASS' if (recalled and t2_hit) else 'FAIL'}** (TTFT {t2['stats']['ttft_ms']} ms) |")
        print(f"| Decode Loop Bounds (cap=12 / EOS) | **{'PASS' if bounds_ok else 'FAIL'}** ({cap_res['stats']['decode_tokens']}/12 length, {eos_res['stats']['decode_tokens']}/64 stop) |")
        print(f"| Mid-Stream Cancel (abort @ 8 tok) | **{'PASS' if cancel_ok else 'FAIL'}** (first SSE {first_chunk_ms} ms) |")
        print(f"| 8x Burst (`MAX_QUEUE_SIZE=4`) & 422 Guard | **{ok_count}x `200`, {rejected_count}x `429` ({shed_latencies} ms), {err_5xx}x `5xx`** · 422={'PASS' if guard_ok else 'FAIL'} |")


if __name__ == "__main__":
    asyncio.run(run_benchmarks())
