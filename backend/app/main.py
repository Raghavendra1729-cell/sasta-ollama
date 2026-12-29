import contextlib
import ipaddress
import logging
import os
import socket
import sys
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.chat import router as chat_router
from app.api.middleware import BodySizeLimitMiddleware, RequestContextMiddleware
from app.api.system import router as system_router
from app.api.system import v1_router as system_v1_router
from app.config import PROJECT_ROOT, Settings, settings
from app.errors import install_error_handlers
from app.logging_setup import configure_logging
from app.services.engine import Engine, load_engine
from app.services.model_host import ModelHost

logger = logging.getLogger("sasta_ollama")

# The GPU thread gives up the GIL on every MLX sync. With a shorter interval it gets it back sooner.
SWITCH_INTERVAL_S = 0.001

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def create_app(
    engine_loader: Callable[[Settings], Engine] = load_engine, config: Settings = settings
) -> FastAPI:
    configure_logging(config.log_level)
    sys.setswitchinterval(SWITCH_INTERVAL_S)
    host = ModelHost(config, engine_loader)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not config.shared_secret and not _is_loopback(config.host):
            logger.warning("HOST=%s is not loopback and SHARED_SECRET is empty", config.host)
        host.start()
        yield
        logger.info("Shutting down GPU loop")
        host.shutdown()

    app = FastAPI(title="Sasta Ollama", lifespan=lifespan)
    app.state.settings = config
    app.state.host = host

    app.add_middleware(BodySizeLimitMiddleware, max_bytes=config.max_body_bytes)
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(config.cors_origins),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-Id"],
    )
    install_error_handlers(app)

    if (FRONTEND_DIST / "index.html").is_file():
        if (FRONTEND_DIST / "assets").is_dir():
            app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

        @app.get("/", include_in_schema=False)
        def serve_frontend():
            return FileResponse(FRONTEND_DIST / "index.html")

    app.include_router(system_router)
    app.include_router(system_v1_router)
    app.include_router(chat_router)
    return app


app = create_app()


class Server(uvicorn.Server):
    """uvicorn runs the lifespan shutdown only after every open request has ended, so the GPU
    loop is stopped as soon as the stop signal arrives and running requests end with
    shutting_down instead of holding the server open until their last token."""

    def handle_exit(self, sig, frame) -> None:
        threading.Thread(target=self.config.app.state.host.shutdown, daemon=True).start()
        super().handle_exit(sig, frame)


def exit_if_port_taken(host: str, port: int) -> None:
    """Stops with a clear message before the model loads. uvicorn binds only after startup, and
    its own bind error is easy to miss among the log lines."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError as error:
            raise SystemExit(
                f"Cannot listen on {host}:{port} ({error.strerror}). If another server is "
                "running there, stop it, or set PORT in .env."
            ) from error


def serve(app: FastAPI, config: Settings) -> None:
    exit_if_port_taken(config.host, config.port)
    options = uvicorn.Config(
        app, host=config.host, port=config.port, log_config=None, access_log=False
    )
    # uvicorn raises Ctrl+C once more after its own shutdown, and that would print a traceback.
    with contextlib.suppress(KeyboardInterrupt):
        Server(options).run()


if __name__ == "__main__":
    serve(app, settings)
    # A normal exit waits for all threads, so Ctrl+C would not stop the first download of the model.
    os._exit(0)
