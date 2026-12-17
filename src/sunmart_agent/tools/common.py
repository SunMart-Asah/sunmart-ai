"""Shared constants and date/limit helpers for agent tools."""
from __future__ import annotations

from datetime import date

from sunmart_api.config import backend_settings

MAX_TOOL_ITEMS = 20
STATUS_PRIORITY = {"Kritis": 0, "Segera restock": 1, "Cek manual": 2, "Aman": 3}


def clamp_limit(limit: int | None, default: int = 15, ceiling: int = MAX_TOOL_ITEMS) -> int:
    """Bound requested tool result count between 1 and MAX_TOOL_ITEMS."""
    if limit is None:
        return default
    return max(1, min(int(limit), ceiling))


def parse_optional_date(raw: str | None) -> date | None:
    """Parse an optional ISO YYYY-MM-DD date string."""
    if not raw or not str(raw).strip():
        return None
    return date.fromisoformat(str(raw).strip())


__all__ = [
    "MAX_TOOL_ITEMS",
    "STATUS_PRIORITY",
    "backend_settings",
    "clamp_limit",
    "parse_optional_date",
]
