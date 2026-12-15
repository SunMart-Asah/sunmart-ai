"""Healthcheck schema for sunmart_api."""
from __future__ import annotations

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    model_version: str
    last_train_origin: str | None = None
    supabase_configured: bool = False
