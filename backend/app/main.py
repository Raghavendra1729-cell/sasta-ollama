import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.chat import router as chat_router
from app.api.system import router as system_router
from app.config import PROJECT_ROOT, settings
from app.services.engine import LocalEngine
from app.services.metrics import MetricsService
from app.services.scheduler import InferenceScheduler

logging.basicConfig(
    level=getattr(logging, settings.log_level, logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("sasta_ollama")

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading %s onto Apple Silicon GPU...", settings.model_id)
    engine = LocalEngine(model_id=settings.model_id)
    scheduler = InferenceScheduler(engine=engine, max_queue_size=settings.max_queue_size)

    app.state.engine = engine
    app.state.scheduler = scheduler
    app.state.metrics = MetricsService()

    display_host = "127.0.0.1" if settings.host == "0.0.0.0" else settings.host
    logger.info(
        "Model ready in %.2fs — http://%s:%d",
        engine.load_time_s,
        display_host,
        settings.port,
    )

    yield

    logger.info("Shutting down GPU worker thread...")
    scheduler.shutdown()


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if (FRONTEND_DIST / "index.html").is_file():
    if (FRONTEND_DIST / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    def serve_frontend():
        return FileResponse(FRONTEND_DIST / "index.html")


app.include_router(system_router)
app.include_router(chat_router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host=settings.host, port=settings.port)
