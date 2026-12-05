from fastapi import APIRouter, Request

from app.config import settings

router = APIRouter(tags=["System"])


@router.get("/")
def root():
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "model": settings.model_id,
        "docs": "/docs",
        "health": "/health",
        "metrics": "/metrics",
        "chat_endpoint": "/v1/chat/completions",
    }


@router.get("/health")
def health(request: Request):
    engine = request.app.state.engine
    scheduler = request.app.state.scheduler
    return {
        "status": "ok",
        "service": settings.app_name,
        "model": settings.model_id,
        "load_time_s": engine.load_time_s if engine else None,
        "queue_depth": scheduler.stats()["queue_depth"] if scheduler else 0,
    }


@router.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": settings.model_id,
                "object": "model",
                "owned_by": "local-mlx",
            }
        ],
    }


@router.get("/metrics")
def metrics(request: Request):
    engine = request.app.state.engine
    scheduler = request.app.state.scheduler
    return request.app.state.metrics.snapshot(
        model_id=settings.model_id,
        cache_stats=engine.prefix_cache.stats(),
        scheduler_stats=scheduler.stats(),
    )


@router.post("/cache/clear")
def clear_cache(request: Request):
    request.app.state.engine.prefix_cache.clear()
    return {"status": "cleared"}
