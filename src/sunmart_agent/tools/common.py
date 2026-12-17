"""Shared constants, date/limit helpers, and backend client helpers for agent tools."""
from __future__ import annotations

from datetime import date
from typing import Any

import httpx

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


def fetch_backend_stock_page(
    base_url: str,
    token: str,
    query: str | None = None,
    category: str | None = None,
    stock_status: str | None = None,
    page: int = 1,
    size: int = 15,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Fetch product stock rows from the configured Full-Stack backend endpoint."""
    headers = {"X-API-Key": f"{token}"} if token else {}
    params: dict[str, str] = {"page": str(page), "size": str(size)}
    if query:
        params["q"] = query
    if category:
        params["category"] = category
    if stock_status:
        params["status"] = stock_status

    owns_client = client is None
    http = client or httpx.Client(timeout=15.0)
    try:
        resp = http.get(f"{base_url}/ml/products", params=params, headers=headers)
        resp.raise_for_status()
        return resp.json()
    finally:
        if owns_client:
            http.close()


__all__ = [
    "MAX_TOOL_ITEMS",
    "STATUS_PRIORITY",
    "backend_settings",
    "clamp_limit",
    "fetch_backend_stock_page",
    "parse_optional_date",
]
