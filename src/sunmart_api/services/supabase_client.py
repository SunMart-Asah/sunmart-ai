"""Shared Supabase PostgREST configuration, headers, and HTTP error formatting."""
from __future__ import annotations

import httpx

from sunmart_api.config import supabase_settings


class SupabaseConfigError(RuntimeError):
    """Raised when Supabase credentials are missing for endpoints that require DB access."""


def is_supabase_configured() -> bool:
    """Return True when both SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY are non-empty."""
    url, key = supabase_settings()
    return bool(url and key)


def supabase_headers(key: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    """Build PostgREST headers (omits Authorization Bearer for non-JWT sb_secret_* keys)."""
    hdrs = {
        "apikey": key,
        "Content-Type": "application/json",
    }
    if not key.startswith("sb_secret_"):
        hdrs["Authorization"] = f"Bearer {key}"
    if extra:
        hdrs.update(extra)
    return hdrs


def http_error_detail(exc: httpx.HTTPError) -> str:
    """Format httpx error including up to 300 chars of response body when available."""
    if isinstance(exc, httpx.HTTPStatusError):
        body = exc.response.text.strip()
        if body:
            return f"{exc} | body={body[:300]}"
    return str(exc)
