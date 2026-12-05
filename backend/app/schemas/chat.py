from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from app.config import settings


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(..., min_length=1)

    @field_validator("content")
    @classmethod
    def content_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("content must not be blank or whitespace-only")
        return value


class ChatRequest(BaseModel):
    model: Optional[str] = settings.model_id
    messages: list[ChatMessage] = Field(..., min_length=1)
    max_tokens: int = Field(default=256, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_k: int = Field(default=40, ge=0, le=200)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    stream: bool = False
    use_prefix_cache: bool = True
