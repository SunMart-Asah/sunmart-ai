"""Agent chat schemas for POST /chat and GET /chat/history."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChatHistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str | None = Field(default=None, min_length=1)


class ChatResponse(BaseModel):
    reply: str
    session_id: str | None = None
    tools_used: list[str] = Field(default_factory=list)
    fallback_used: bool = False


class ChatHistoryResponse(BaseModel):
    session_id: str
    items: list[ChatHistoryItem]
