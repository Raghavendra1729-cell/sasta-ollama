import hmac
from typing import Annotated

from fastapi import Depends, Header, Request

from app.errors import ApiError
from app.services.model_host import ModelHost
from app.services.scheduler import BatchScheduler


def require_shared_secret(
    request: Request,
    x_shared_secret: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> None:
    secret = request.app.state.settings.shared_secret.encode()
    if not secret:
        return
    bearer = authorization[7:] if (authorization or "").lower().startswith("bearer ") else ""
    candidates = ((x_shared_secret or "").encode(), bearer.encode())
    matches = [hmac.compare_digest(given, secret) for given in candidates]
    if not any(matches):
        raise ApiError(
            401,
            "Missing or wrong secret. Send X-Shared-Secret or Authorization: Bearer.",
            code="invalid_shared_secret",
        )


def get_host(request: Request) -> ModelHost:
    return request.app.state.host


def get_scheduler(request: Request) -> BatchScheduler:
    host = get_host(request)
    if host.scheduler is None:
        message = host.error if host.error else "Model is still loading."
        raise ApiError(503, message, code="model_not_loaded", headers={"Retry-After": "5"})
    return host.scheduler


Host = Annotated[ModelHost, Depends(get_host)]
Scheduler = Annotated[BatchScheduler, Depends(get_scheduler)]
