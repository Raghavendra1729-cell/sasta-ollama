import time

from fastapi import APIRouter, Depends
from fastapi.responses import PlainTextResponse

from app.api.deps import Host, Scheduler, require_shared_secret
from app.errors import ApiError
from app.services.prometheus import PROMETHEUS_CONTENT_TYPE, render_metrics

router = APIRouter(tags=["System"])
v1_router = APIRouter(prefix="/v1", tags=["System"], dependencies=[Depends(require_shared_secret)])

STARTED_AT = int(time.time())


def model_object(model_id: str) -> dict:
    return {"id": model_id, "object": "model", "created": STARTED_AT, "owned_by": "sasta-ollama"}


@router.get("/health")
async def health(host: Host):
    scheduler = host.scheduler
    status = "error" if host.error else "ok" if scheduler else "loading"
    counts = scheduler.stats() if scheduler else {}
    body = {
        "status": status,
        "model_loaded": scheduler is not None,
        "model": host.settings.model_id,
        "active": counts.get("active", 0),
        "waiting": counts.get("waiting", 0),
    }
    if host.error:
        body["error"] = host.error
    return body


@router.get("/metrics", dependencies=[Depends(require_shared_secret)])
async def metrics(scheduler: Scheduler):
    return PlainTextResponse(render_metrics(scheduler.stats()), media_type=PROMETHEUS_CONTENT_TYPE)


@v1_router.get("/models")
async def list_models(host: Host):
    return {"object": "list", "data": [model_object(host.settings.model_id)]}


@v1_router.get("/models/{model_id:path}")
async def get_model(model_id: str, host: Host):
    if model_id != host.settings.model_id:
        raise ApiError(
            404, f"The model '{model_id}' does not exist", param="model", code="model_not_found"
        )
    return model_object(host.settings.model_id)


@v1_router.get("/stats")
async def stats(host: Host, scheduler: Scheduler):
    return {
        **scheduler.stats(),
        "batching": host.settings.batching,
        "prefix_cache": scheduler.engine.prefix_cache.stats(),
    }


@v1_router.post("/cache/clear")
async def clear_cache(scheduler: Scheduler):
    scheduler.engine.prefix_cache.clear()
    return {"status": "cleared"}
