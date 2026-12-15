import json

from app.errors import error_body


def sse(payload: dict | str) -> str:
    return f"data: {payload if isinstance(payload, str) else json.dumps(payload)}\n\n"


SSE_DONE = sse("[DONE]")


def sse_error(message: str, code: str | None = None) -> str:
    return sse(error_body(message, "server_error", code=code))
