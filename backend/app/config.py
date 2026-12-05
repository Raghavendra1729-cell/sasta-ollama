import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def _parse_origins(raw: str) -> tuple[str, ...]:
    return tuple(origin.strip() for origin in raw.split(",") if origin.strip())


@dataclass(frozen=True)
class Settings:
    app_name: str = os.getenv("APP_NAME", "Sasta Ollama")
    app_version: str = os.getenv("APP_VERSION", "1.0.0")
    model_id: str = os.getenv("MODEL_ID", "mlx-community/Qwen2.5-3B-Instruct-4bit")
    host: str = os.getenv("HOST", "127.0.0.1")
    port: int = int(os.getenv("PORT", "8000"))
    log_level: str = os.getenv("LOG_LEVEL", "INFO").upper()

    cors_origins: tuple[str, ...] = _parse_origins(
        os.getenv(
            "CORS_ORIGINS",
            "http://127.0.0.1:8000,http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173",
        )
    )

    max_queue_size: int = int(os.getenv("MAX_QUEUE_SIZE", "4"))
    prefix_cache_max_entries: int = int(os.getenv("PREFIX_CACHE_MAX_ENTRIES", "8"))
    prefix_cache_max_mb: float = float(os.getenv("PREFIX_CACHE_MAX_MB", "512"))
    prefix_cache_ttl_s: float = float(os.getenv("PREFIX_CACHE_TTL_S", "300"))
    prefill_chunk_size: int = int(os.getenv("PREFILL_CHUNK_SIZE", "512"))

    def __post_init__(self) -> None:
        if not (1 <= self.port <= 65535):
            raise ValueError(f"PORT must be between 1 and 65535, got {self.port}")
        if self.max_queue_size < 1:
            raise ValueError(f"MAX_QUEUE_SIZE must be >= 1, got {self.max_queue_size}")
        if self.prefix_cache_max_entries < 1:
            raise ValueError(
                f"PREFIX_CACHE_MAX_ENTRIES must be >= 1, got {self.prefix_cache_max_entries}"
            )
        if self.prefix_cache_max_mb <= 0:
            raise ValueError(f"PREFIX_CACHE_MAX_MB must be > 0, got {self.prefix_cache_max_mb}")
        if self.prefix_cache_ttl_s <= 0:
            raise ValueError(f"PREFIX_CACHE_TTL_S must be > 0, got {self.prefix_cache_ttl_s}")
        if self.prefill_chunk_size < 1:
            raise ValueError(f"PREFILL_CHUNK_SIZE must be >= 1, got {self.prefill_chunk_size}")


settings = Settings()
