import logging
import threading
from collections.abc import Callable

from app.config import Settings
from app.services.engine import Engine
from app.services.scheduler import BatchScheduler

logger = logging.getLogger("sasta_ollama")

MODEL_LOAD_FAILED = "model failed to load; see server log"


class ModelHost:
    """Loads the engine in a background thread so the server answers while the model loads."""

    def __init__(self, settings: Settings, engine_loader: Callable[[Settings], Engine]) -> None:
        self.settings = settings
        self.scheduler: BatchScheduler | None = None
        self.error: str | None = None
        self._engine_loader = engine_loader
        self._lock = threading.Lock()
        self._stopping = False
        self._thread = threading.Thread(target=self._load, name="model-loader", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _load(self) -> None:
        settings = self.settings
        logger.info("Loading %s", settings.model_id)
        try:
            engine = self._engine_loader(settings)
            scheduler = BatchScheduler(
                engine=engine,
                max_batch=settings.effective_max_batch,
                max_queue=settings.max_queue,
                max_context=settings.max_context_tokens,
            )
        except Exception:
            logger.exception("Model load failed")
            self.error = MODEL_LOAD_FAILED
            return
        with self._lock:
            stopping = self._stopping
            if not stopping:
                self.scheduler = scheduler
        if stopping:
            scheduler.shutdown()
            return
        logger.info("Model ready in %.2fs", engine.load_time_s)

    def shutdown(self) -> None:
        with self._lock:
            self._stopping = True
            scheduler = self.scheduler
        if scheduler is not None:
            scheduler.shutdown()
