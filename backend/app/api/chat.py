import asyncio
import json
import time
import uuid

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.config import settings
from app.schemas.chat import ChatRequest
from app.services.scheduler import QueueFullError

router = APIRouter(tags=["Inference"])


async def _next_event_or_cancel(
    out_queue: asyncio.Queue,
    request: Request,
    cancel_event,
) -> dict | None:
    while True:
        try:
            return await asyncio.wait_for(out_queue.get(), timeout=0.25)
        except asyncio.TimeoutError:
            if await request.is_disconnected():
                cancel_event.set()
                return None


@router.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest, request: Request):
    scheduler = request.app.state.scheduler
    metrics_service = request.app.state.metrics

    params = {
        "messages": [m.model_dump() for m in req.messages],
        "max_tokens": req.max_tokens,
        "temperature": req.temperature,
        "top_k": req.top_k,
        "top_p": req.top_p,
        "use_prefix_cache": req.use_prefix_cache,
    }

    loop = asyncio.get_running_loop()
    try:
        out_queue, cancel_event = scheduler.submit(params, loop)
    except QueueFullError as exc:
        raise HTTPException(
            status_code=429,
            detail=str(exc),
            headers={"Retry-After": "2"},
        ) from exc

    req_id = f"chatcmpl-{uuid.uuid4().hex[:10]}"
    created = int(time.time())

    if req.stream:

        async def event_stream():
            stream_done = False
            try:
                while True:
                    event = await _next_event_or_cancel(out_queue, request, cancel_event)
                    if event is None:
                        stream_done = True
                        break
                    if "error" in event:
                        yield f"data: {json.dumps({'error': event['error']})}\n\n"
                        break

                    if event["finish_reason"] is not None:
                        if event["stats"]:
                            metrics_service.record(event["stats"])
                        chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": settings.model_id,
                            "choices": [
                                {"index": 0, "delta": {}, "finish_reason": event["finish_reason"]}
                            ],
                            "stats": event["stats"],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                    else:
                        chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": settings.model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": event["text"]},
                                    "finish_reason": None,
                                }
                            ],
                            "itl_ms": event.get("itl_ms", 0.0),
                            "top_candidates": event["top_candidates"],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"

                yield "data: [DONE]\n\n"
            except asyncio.CancelledError:
                cancel_event.set()
                raise
            finally:
                if not stream_done:
                    cancel_event.set()

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    chunks: list[str] = []
    finish_reason = "stop"
    stats = {}
    stream_done = False

    try:
        while True:
            event = await _next_event_or_cancel(out_queue, request, cancel_event)
            if event is None:
                stream_done = True
                break
            if "error" in event:
                raise HTTPException(status_code=500, detail=event["error"])
            if event["text"]:
                chunks.append(event["text"])
            if event["finish_reason"] is not None:
                finish_reason = event["finish_reason"]
                stats = event["stats"] or {}
    except asyncio.CancelledError:
        cancel_event.set()
        raise
    finally:
        if not stream_done:
            cancel_event.set()

    if stats:
        metrics_service.record(stats)

    return {
        "id": req_id,
        "object": "chat.completion",
        "created": created,
        "model": settings.model_id,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "".join(chunks)},
                "finish_reason": finish_reason,
            }
        ],
        "stats": stats,
    }
