from app.config import Settings
from app.errors import ApiError
from app.schemas.chat import ChatRequest


def check_request(req: ChatRequest, settings: Settings) -> None:
    model_id = settings.model_id
    if req.model is not None and req.model != model_id:
        raise ApiError(404, f"unknown model '{req.model}'", param="model", code="model_not_found")
    if req.n != 1:
        raise ApiError(400, "only n=1 is supported", param="n")
    if len(req.messages) > settings.max_messages:
        raise ApiError(
            400, f"at most {settings.max_messages} messages are allowed", param="messages"
        )
    for index, message in enumerate(req.messages):
        if len(message.content) > settings.max_message_chars:
            raise ApiError(
                400,
                f"content is longer than {settings.max_message_chars} characters",
                param=f"messages.{index}.content",
            )
