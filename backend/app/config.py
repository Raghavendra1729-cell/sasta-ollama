import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if not os.getenv("SASTA_SKIP_DOTENV"):
    load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_K = 0
DEFAULT_TOP_P = 0.9
DEFAULT_MAX_TOKENS = 256


def _parse_origins(raw: str) -> tuple[str, ...]:
    return tuple(origin.strip() for origin in raw.split(",") if origin.strip())


@dataclass(frozen=True)
class Settings:
    model_id: str = "mlx-community/Qwen2.5-3B-Instruct-4bit"
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"
    shared_secret: str = field(default="", repr=False)
    cors_origins: tuple[str, ...] = (
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://localhost:5173",
    )

    batching: str = "on"
    max_batch: int = 8
    max_queue: int = 8
    max_context_tokens: int = 8192
    prefix_cache_max_entries: int = 8
    prefix_cache_max_mb: float = 512
    prefix_cache_ttl_s: float = 300
    prefill_chunk_size: int = 512
    prefill_chunk_busy: int = 128
    max_messages: int = 64
    max_message_chars: int = 100000
    max_body_bytes: int = 1000000

    @classmethod
    def from_env(cls) -> "Settings":
        defaults = cls()
        env = os.environ.get
        return cls(
            model_id=env("MODEL_ID", defaults.model_id),
            host=env("HOST", defaults.host),
            port=int(env("PORT", defaults.port)),
            log_level=env("LOG_LEVEL", defaults.log_level).upper(),
            shared_secret=env("SHARED_SECRET", defaults.shared_secret),
            cors_origins=_parse_origins(env("CORS_ORIGINS", ",".join(defaults.cors_origins))),
            batching=env("BATCHING", defaults.batching).lower(),
            max_batch=int(env("MAX_BATCH", defaults.max_batch)),
            max_queue=int(env("MAX_QUEUE", defaults.max_queue)),
            max_context_tokens=int(env("MAX_CONTEXT_TOKENS", defaults.max_context_tokens)),
            prefix_cache_max_entries=int(
                env("PREFIX_CACHE_MAX_ENTRIES", defaults.prefix_cache_max_entries)
            ),
            prefix_cache_max_mb=float(env("PREFIX_CACHE_MAX_MB", defaults.prefix_cache_max_mb)),
            prefix_cache_ttl_s=float(env("PREFIX_CACHE_TTL_S", defaults.prefix_cache_ttl_s)),
            prefill_chunk_size=int(env("PREFILL_CHUNK_SIZE", defaults.prefill_chunk_size)),
            prefill_chunk_busy=int(env("PREFILL_CHUNK_BUSY", defaults.prefill_chunk_busy)),
            max_messages=int(env("MAX_MESSAGES", defaults.max_messages)),
            max_message_chars=int(env("MAX_MESSAGE_CHARS", defaults.max_message_chars)),
            max_body_bytes=int(env("MAX_BODY_BYTES", defaults.max_body_bytes)),
        )

    def __post_init__(self) -> None:
        if not (1 <= self.port <= 65535):
            raise ValueError(f"PORT must be between 1 and 65535, got {self.port}")
        if self.batching not in ("on", "off"):
            raise ValueError(f"BATCHING must be 'on' or 'off', got {self.batching!r}")
        if self.max_batch < 1:
            raise ValueError(f"MAX_BATCH must be >= 1, got {self.max_batch}")
        if self.max_queue < 1:
            raise ValueError(f"MAX_QUEUE must be >= 1, got {self.max_queue}")
        if self.max_context_tokens < 1:
            raise ValueError(f"MAX_CONTEXT_TOKENS must be >= 1, got {self.max_context_tokens}")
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
        if self.prefill_chunk_busy < 1:
            raise ValueError(f"PREFILL_CHUNK_BUSY must be >= 1, got {self.prefill_chunk_busy}")
        if self.max_messages < 1:
            raise ValueError(f"MAX_MESSAGES must be >= 1, got {self.max_messages}")
        if self.max_message_chars < 1:
            raise ValueError(f"MAX_MESSAGE_CHARS must be >= 1, got {self.max_message_chars}")
        if self.max_body_bytes < 1:
            raise ValueError(f"MAX_BODY_BYTES must be >= 1, got {self.max_body_bytes}")

    @property
    def effective_max_batch(self) -> int:
        return self.max_batch if self.batching == "on" else 1


settings = Settings.from_env()
