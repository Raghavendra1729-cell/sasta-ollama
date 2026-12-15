import time
import uuid
from collections.abc import Callable
from typing import Any

from app.schemas.chat import ChatRequest
from app.services.engine import Engine
from app.services.sampler import SamplingParams
from app.services.scheduler import DoneEvent, GenRequest, TokenEvent


def build_gen_request(
    engine: Engine, req: ChatRequest, request_id: str, emit: Callable[[Any], None]
) -> GenRequest:
    messages = [m.model_dump() for m in req.messages]
    prompt_ids = engine.encode_chat(messages)
    return GenRequest(
        id=request_id,
        prompt_ids=prompt_ids,
        params=SamplingParams(
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            max_tokens=req.token_limit,
            stop=req.stop_list,
        ),
        emit=emit,
        debug=req.debug,
        prefix_key=engine.prefix_key(messages, prompt_ids, req.use_prefix_cache),
    )


def usage_of(done: DoneEvent) -> dict[str, int]:
    return {
        "prompt_tokens": done.prompt_tokens,
        "completion_tokens": done.completion_tokens,
        "total_tokens": done.prompt_tokens + done.completion_tokens,
    }


class CompletionFormat:
    def __init__(self, model_id: str, tokenizer: Any, debug: bool) -> None:
        self.id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        self.created = int(time.time())
        self.model_id = model_id
        self.tokenizer = tokenizer
        self.debug = debug

    def _envelope(self, object_name: str, choices: list[dict], **extra: Any) -> dict:
        return {
            "id": self.id,
            "object": object_name,
            "created": self.created,
            "model": self.model_id,
            "choices": choices,
            **extra,
        }

    def _chunk(self, delta: dict, finish_reason: str | None, **extra: Any) -> dict:
        choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
        return self._envelope("chat.completion.chunk", [choice], **extra)

    def role_chunk(self) -> dict:
        return self._chunk({"role": "assistant", "content": ""}, None)

    def token_chunk(self, event: TokenEvent) -> dict | None:
        if not event.text:
            return None
        extra = {}
        if self.debug:
            top5 = [
                {"token": self.tokenizer.decode([token_id]), "p": p}
                for token_id, p in event.top5 or []
            ]
            extra["sasta"] = {
                "step": event.step,
                "itl_ms": event.itl_ms,
                "batch_size": event.batch_size,
                "top5": top5,
            }
        return self._chunk({"content": event.text}, None, **extra)

    def finish_chunk(self, done: DoneEvent) -> dict:
        extra = {"sasta": {"stats": done.stats}} if self.debug else {}
        return self._chunk({}, done.finish_reason, **extra)

    def usage_chunk(self, done: DoneEvent) -> dict:
        return self._envelope("chat.completion.chunk", [], usage=usage_of(done))

    def completion(self, text: str, done: DoneEvent) -> dict:
        message = {"role": "assistant", "content": text}
        choice = {"index": 0, "message": message, "finish_reason": done.finish_reason}
        extra = {"sasta": done.stats} if self.debug else {}
        return self._envelope("chat.completion", [choice], usage=usage_of(done), **extra)
