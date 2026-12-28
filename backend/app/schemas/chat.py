from collections.abc import Callable
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.config import DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE, DEFAULT_TOP_K, DEFAULT_TOP_P
from app.errors import ApiError


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: Literal["system", "user", "assistant"]
    content: str

    @field_validator("role", mode="before")
    @classmethod
    def developer_is_system(cls, value: Any) -> Any:
        return "system" if value == "developer" else value

    @field_validator("content", mode="before")
    @classmethod
    def join_text_parts(cls, value: Any) -> Any:
        if not isinstance(value, list):
            return value
        texts = []
        for part in value:
            if not isinstance(part, dict) or part.get("type") != "text":
                raise ValueError("only text content parts are supported")
            if not isinstance(part.get("text"), str):
                raise ValueError("a text content part needs a string in 'text'")
            texts.append(part["text"])
        return "\n".join(texts)

    @field_validator("content")
    @classmethod
    def content_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("content must not be blank or whitespace-only")
        try:
            value.encode()
        except UnicodeEncodeError as error:
            # half of an emoji, for example, when a client cut the text in the middle of one
            raise ValueError("content is not valid Unicode text") from error
        return value


NULLABLE_FIELDS = {"temperature", "top_p", "top_k", "stream", "n", "stop", "stream_options"}


def _is_nonzero(value: Any) -> bool:
    return value is not None and (isinstance(value, bool) or value != 0)


UNSUPPORTED_FIELDS: dict[str, tuple[Callable[[Any], bool], str]] = {
    "response_format": (
        lambda v: v is not None and v != {"type": "text"},
        "response_format is not supported by this server (plain text only)",
    ),
    "tools": (bool, "tools is not supported by this server"),
    "tool_choice": (
        lambda v: v is not None and v != "none",
        "tool_choice is not supported by this server",
    ),
    "functions": (bool, "functions is not supported by this server"),
    "function_call": (
        lambda v: v is not None and v != "none",
        "function_call is not supported by this server",
    ),
    "logprobs": (bool, "logprobs is not supported by this server"),
    "top_logprobs": (lambda v: v is not None, "top_logprobs is not supported by this server"),
    "logit_bias": (bool, "logit_bias is not supported by this server"),
    "presence_penalty": (_is_nonzero, "presence_penalty is not supported by this server"),
    "frequency_penalty": (_is_nonzero, "frequency_penalty is not supported by this server"),
    "seed": (lambda v: v is not None, "seed is not supported by this server"),
}


def reject_unsupported(data: dict[str, Any]) -> None:
    for field, (is_unsupported, message) in UNSUPPORTED_FIELDS.items():
        if field in data and is_unsupported(data[field]):
            raise ApiError(400, message, param=field, code="unsupported_parameter")
    messages = data.get("messages")
    if isinstance(messages, list):
        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                continue
            if message.get("role") == "tool" or (
                message.get("role") == "assistant" and message.get("tool_calls")
            ):
                raise ApiError(
                    400,
                    "tool messages are not supported by this server",
                    param=f"messages.{index}",
                    code="unsupported_parameter",
                )


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="ignore")

    include_usage: bool = False


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str | None = None
    messages: list[ChatMessage] = Field(..., min_length=1)
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    temperature: float = Field(default=DEFAULT_TEMPERATURE, ge=0.0, le=2.0)
    top_k: int = Field(default=DEFAULT_TOP_K, ge=0, le=200)
    top_p: float = Field(default=DEFAULT_TOP_P, gt=0.0, le=1.0)
    stop: str | Annotated[list[str], Field(max_length=4)] | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    n: int = 1
    debug: bool = False
    use_prefix_cache: bool = True

    @model_validator(mode="before")
    @classmethod
    def check_and_normalize(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        reject_unsupported(data)
        return {k: v for k, v in data.items() if v is not None or k not in NULLABLE_FIELDS}

    @property
    def token_limit(self) -> int:
        for value in (self.max_completion_tokens, self.max_tokens):
            if value is not None:
                return value
        return DEFAULT_MAX_TOKENS

    @property
    def stop_list(self) -> list[str]:
        if self.stop is None:
            return []
        return [self.stop] if isinstance(self.stop, str) else self.stop

    @property
    def include_usage(self) -> bool:
        return self.stream_options is not None and self.stream_options.include_usage
