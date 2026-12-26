import os

os.environ["SASTA_SKIP_DOTENV"] = "1"
for name, value in {
    "MODEL_ID": "mlx-community/Qwen2.5-3B-Instruct-4bit",
    "HOST": "127.0.0.1",
    "PORT": "8000",
    "LOG_LEVEL": "INFO",
    "SHARED_SECRET": "",
    "CORS_ORIGINS": "http://127.0.0.1:8000,http://localhost:8000,http://localhost:5173",
    "BATCHING": "on",
    "MAX_BATCH": "8",
    "MAX_QUEUE": "8",
    "MAX_CONTEXT_TOKENS": "8192",
    "PREFIX_CACHE_MAX_ENTRIES": "8",
    "PREFIX_CACHE_MAX_MB": "512",
    "PREFIX_CACHE_TTL_S": "300",
    "PREFILL_CHUNK_SIZE": "512",
    "PREFILL_CHUNK_BUSY": "128",
    "MAX_MESSAGES": "64",
    "MAX_MESSAGE_CHARS": "100000",
    "MAX_BODY_BYTES": "1000000",
}.items():
    os.environ[name] = value

import mlx.core as mx  # noqa: E402


def pytest_runtest_setup(item):
    mx.set_default_device(mx.gpu if item.get_closest_marker("gpu") else mx.cpu)
