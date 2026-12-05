import threading
import time
from typing import Any, Generator, Optional

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from app.config import settings
from app.services.cache import PrefixKVCache


def sample_next_token(
    logits: mx.array,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
) -> tuple[int, list[tuple[int, float]]]:
    logits = logits.astype(mx.float32)

    inspect_temp = temperature if temperature > 0.0 else 1.0
    probs = mx.softmax(logits / inspect_temp, axis=-1)

    top5_ids = mx.argsort(-probs)[:5]
    top5_probs = probs[top5_ids]
    mx.eval(top5_ids, top5_probs)
    top5 = [(int(tid), round(float(p), 4)) for tid, p in zip(top5_ids.tolist(), top5_probs.tolist())]

    if temperature <= 0.0:
        return int(mx.argmax(logits).item()), top5

    vocab_size = probs.shape[-1]
    if 0 < top_k < vocab_size:
        threshold = -mx.partition(-probs, kth=top_k - 1)[top_k - 1]
        probs = mx.where(probs >= threshold, probs, 0.0)

    if 0.0 < top_p < 1.0:
        sorted_idx = mx.argsort(-probs)
        sorted_probs = probs[sorted_idx]
        cum_probs = mx.cumsum(sorted_probs)
        keep_mask = (cum_probs - sorted_probs) < top_p
        kept_probs = mx.where(keep_mask, sorted_probs, 0.0)
        norm_probs = kept_probs / mx.maximum(mx.sum(kept_probs), 1e-12)
        pick = mx.random.categorical(mx.log(mx.maximum(norm_probs, 1e-12)))
        return int(sorted_idx[pick].item()), top5

    norm_probs = probs / mx.maximum(mx.sum(probs), 1e-12)
    return int(mx.random.categorical(mx.log(mx.maximum(norm_probs, 1e-12))).item()), top5


class LocalEngine:
    def __init__(self, model_id: str = settings.model_id) -> None:
        self.model_id = model_id
        t0 = time.perf_counter()
        self.model, self.tokenizer = load(model_id)
        self.load_time_s = round(time.perf_counter() - t0, 2)

        self.prefix_cache = PrefixKVCache(
            max_entries=settings.prefix_cache_max_entries,
            max_memory_mb=settings.prefix_cache_max_mb,
            ttl_seconds=settings.prefix_cache_ttl_s,
        )

        self.eos_ids: set[int] = set()
        if getattr(self.tokenizer, "eos_token_ids", None):
            self.eos_ids.update(self.tokenizer.eos_token_ids)
        elif getattr(self.tokenizer, "eos_token_id", None) is not None:
            self.eos_ids.add(int(self.tokenizer.eos_token_id))

    def _find_system_prefix_len(
        self, messages: list[dict[str, str]], full_ids: list[int]
    ) -> int:
        if not messages or messages[0].get("role") != "system":
            return 0
        sys_text = self.tokenizer.apply_chat_template(
            [messages[0]],
            add_generation_prompt=False,
            tokenize=False,
        )
        sys_ids = self.tokenizer.encode(sys_text)
        if 0 < len(sys_ids) < len(full_ids) and full_ids[: len(sys_ids)] == sys_ids:
            return len(sys_ids)
        return 0

    def _prefill_chunks(
        self,
        token_ids: list[int],
        kv_cache: list[Any],
        cancel_event: Optional[threading.Event] = None,
    ) -> Optional[mx.array]:
        last_logits: Optional[mx.array] = None
        for i in range(0, len(token_ids), settings.prefill_chunk_size):
            if cancel_event is not None and cancel_event.is_set():
                return None
            chunk = mx.array([token_ids[i : i + settings.prefill_chunk_size]], dtype=mx.int32)
            logits = self.model(chunk, cache=kv_cache)
            last_logits = logits[0, -1, :]
            mx.eval(last_logits)
        return last_logits

    def stream_generate(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        use_prefix_cache: bool = True,
        cancel_event: Optional[threading.Event] = None,
    ) -> Generator[dict[str, Any], None, None]:
        mx.reset_peak_memory()
        req_start = time.perf_counter()

        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        prompt_ids = self.tokenizer.encode(prompt_text)

        prefix_len = self._find_system_prefix_len(messages, prompt_ids) if use_prefix_cache else 0
        prefix_hit = False
        cached_tokens = 0
        kv_cache = None

        if prefix_len > 0:
            prefix_key = tuple(prompt_ids[:prefix_len])
            kv_cache = self.prefix_cache.get(prefix_key)
            if kv_cache is not None:
                prefix_hit = True
                cached_tokens = prefix_len
            else:
                kv_cache = make_prompt_cache(self.model)
                if self._prefill_chunks(prompt_ids[:prefix_len], kv_cache, cancel_event) is None:
                    yield self._done_event("cancelled", req_start, 0.0, len(prompt_ids), 0, 0, False)
                    return
                self.prefix_cache.put(prefix_key, kv_cache)
            suffix_ids = prompt_ids[prefix_len:]
        else:
            kv_cache = make_prompt_cache(self.model)
            suffix_ids = prompt_ids

        last_logits = self._prefill_chunks(suffix_ids, kv_cache, cancel_event)
        if last_logits is None:
            yield self._done_event("cancelled", req_start, 0.0, len(prompt_ids), cached_tokens, 0, prefix_hit)
            return

        detokenizer = self.tokenizer.detokenizer
        detokenizer.reset()

        decode_tokens = 0
        finish_reason = "length"
        ttft_ms = 0.0
        decode_start = time.perf_counter()
        prev_token_ts = decode_start
        itl_samples_ms: list[float] = []

        for step in range(max_tokens):
            if cancel_event is not None and cancel_event.is_set():
                finish_reason = "cancelled"
                break

            next_id, top5_raw = sample_next_token(
                last_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )

            now = time.perf_counter()
            if step == 0:
                ttft_ms = (now - req_start) * 1000.0
                decode_start = now
                itl_ms = 0.0
            else:
                itl_ms = round((now - prev_token_ts) * 1000.0, 1)
                itl_samples_ms.append(itl_ms)
            prev_token_ts = now

            if next_id in self.eos_ids:
                finish_reason = "stop"
                break

            decode_tokens += 1
            detokenizer.add_token(next_id)
            delta_text = detokenizer.last_segment

            top_candidates = [
                {"token": self.tokenizer.decode([tid]), "prob": prob}
                for tid, prob in top5_raw
            ]

            yield {
                "token_id": next_id,
                "text": delta_text,
                "itl_ms": itl_ms,
                "top_candidates": top_candidates,
                "finish_reason": None,
                "stats": None,
            }

            if step + 1 < max_tokens:
                next_mx = mx.array([[next_id]], dtype=mx.int32)
                logits = self.model(next_mx, cache=kv_cache)
                last_logits = logits[0, -1, :]
                mx.eval(last_logits)

        detokenizer.finalize()
        if detokenizer.last_segment:
            yield {
                "token_id": None,
                "text": detokenizer.last_segment,
                "itl_ms": 0.0,
                "top_candidates": [],
                "finish_reason": None,
                "stats": None,
            }

        yield self._done_event(
            finish_reason,
            req_start,
            ttft_ms,
            len(prompt_ids),
            cached_tokens,
            decode_tokens,
            prefix_hit,
            decode_start,
            itl_samples_ms,
        )

    def _done_event(
        self,
        finish_reason: str,
        req_start: float,
        ttft_ms: float,
        prompt_tokens: int,
        cached_tokens: int,
        decode_tokens: int,
        prefix_hit: bool,
        decode_start: Optional[float] = None,
        itl_samples_ms: Optional[list[float]] = None,
    ) -> dict[str, Any]:
        end = time.perf_counter()
        decode_s = max(end - (decode_start or end), 1e-6)
        samples = sorted(itl_samples_ms or [])
        tpot_ms = round(sum(samples) / len(samples), 1) if samples else 0.0
        p95_idx = min(len(samples) - 1, int(round(0.95 * (len(samples) - 1)))) if samples else 0
        p95_itl_ms = round(samples[p95_idx], 1) if samples else 0.0
        return {
            "token_id": None,
            "text": "",
            "itl_ms": 0.0,
            "top_candidates": [],
            "finish_reason": finish_reason,
            "stats": {
                "ttft_ms": round(ttft_ms, 1),
                "tpot_ms": tpot_ms,
                "p95_itl_ms": p95_itl_ms,
                "total_ms": round((end - req_start) * 1000.0, 1),
                "prompt_tokens": prompt_tokens,
                "cached_prefix_tokens": cached_tokens,
                "prefix_cache_hit": prefix_hit,
                "decode_tokens": decode_tokens,
                "decode_tps": round(decode_tokens / decode_s, 1) if decode_tokens else 0.0,
                "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
            },
        }

    def generate(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        use_prefix_cache: bool = True,
        cancel_event: Optional[threading.Event] = None,
    ) -> dict[str, Any]:
        chunks: list[str] = []
        finish_reason = "stop"
        stats: dict[str, Any] = {}

        for event in self.stream_generate(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            use_prefix_cache=use_prefix_cache,
            cancel_event=cancel_event,
        ):
            if event["text"]:
                chunks.append(event["text"])
            if event["finish_reason"] is not None:
                finish_reason = event["finish_reason"]
                stats = event["stats"] or {}

        return {"text": "".join(chunks), "finish_reason": finish_reason, "stats": stats}
