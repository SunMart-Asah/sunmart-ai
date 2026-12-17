"""Pydantic schemas for Telegram user authorization endpoints."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class TelegramUserUpsertRequest(BaseModel):
    chat_id: str = Field(..., min_length=1, description="Chat ID Telegram (angka, bisa negatif untuk grup)")
    role: Literal["admin", "user"] = Field(..., description="Peran akses bot: 'admin' atau 'user'")
    label: str | None = Field(default=None, max_length=80, description="Catatan nama/jabatan staf (opsional)")


class TelegramUserItem(BaseModel):
    chat_id: str
    role: Literal["admin", "user"]
    label: str | None = None
    source: str
    added_by: str | None = None
    created_at: str | None = None


class TelegramUserListResponse(BaseModel):
    supabase_configured: bool
    total: int
    items: list[TelegramUserItem]


class TelegramUserDeleteResponse(BaseModel):
    chat_id: str
    deleted: bool
