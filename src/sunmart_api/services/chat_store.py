"""Supabase REST repository for shared Web & Telegram chat history."""
from __future__ import annotations

from typing import Any, Literal

import httpx

from sunmart_api.services.supabase_client import (
    SupabaseConfigError,
    http_error_detail,
    supabase_headers,
    supabase_settings,
)

ChannelType = Literal["web", "telegram"]


def fetch_chat_history(
    channel: ChannelType,
    session_id: str,
    limit: int = 8,
    strict: bool = False,
    client: httpx.Client | None = None,
) -> list[dict[str, str]]:
    """Load recent messages ordered oldest -> newest. Returns [] if unconfigured unless strict=True."""
    url, key = supabase_settings()
    if not url or not key:
        if strict:
            raise SupabaseConfigError("SUPABASE_URL dan SUPABASE_SERVICE_ROLE_KEY belum dikonfigurasi")
        return []

    owns_client = client is None
    http = client or httpx.Client(timeout=10.0)
    try:
        resp = http.get(
            f"{url}/rest/v1/chat_messages",
            params={
                "select": "role,content",
                "channel": f"eq.{channel}",
                "session_id": f"eq.{session_id}",
                "order": "created_at.desc,id.desc",
                "limit": str(limit),
            },
            headers=supabase_headers(key),
        )
        resp.raise_for_status()
        rows: list[dict[str, Any]] = resp.json()
        rows.reverse()
        return [{"role": str(r["role"]), "content": str(r["content"])} for r in rows]
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Gagal membaca riwayat chat dari Supabase: {http_error_detail(exc)}") from exc
    finally:
        if owns_client:
            http.close()


def save_chat_exchange(
    channel: ChannelType,
    session_id: str,
    user_text: str,
    assistant_text: str,
    client: httpx.Client | None = None,
) -> bool:
    """Persist one user+assistant turn pair. Returns False cleanly when Supabase is unconfigured."""
    url, key = supabase_settings()
    if not url or not key:
        return False

    owns_client = client is None
    http = client or httpx.Client(timeout=10.0)
    try:
        resp = http.post(
            f"{url}/rest/v1/chat_messages",
            headers=supabase_headers(key, {"Prefer": "return=minimal"}),
            json=[
                {"channel": channel, "session_id": session_id, "role": "user", "content": user_text},
                {"channel": channel, "session_id": session_id, "role": "assistant", "content": assistant_text},
            ],
        )
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Gagal menyimpan riwayat chat ke Supabase: {http_error_detail(exc)}") from exc
    finally:
        if owns_client:
            http.close()
    return True


def clear_chat_history(
    channel: ChannelType,
    session_id: str,
    strict: bool = True,
    client: httpx.Client | None = None,
) -> bool:
    """Delete all saved messages for a channel/session_id."""
    url, key = supabase_settings()
    if not url or not key:
        if strict:
            raise SupabaseConfigError("SUPABASE_URL dan SUPABASE_SERVICE_ROLE_KEY belum dikonfigurasi")
        return False

    owns_client = client is None
    http = client or httpx.Client(timeout=10.0)
    try:
        resp = http.delete(
            f"{url}/rest/v1/chat_messages",
            params={"channel": f"eq.{channel}", "session_id": f"eq.{session_id}"},
            headers=supabase_headers(key, {"Prefer": "return=minimal"}),
        )
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Gagal menghapus riwayat chat dari Supabase: {http_error_detail(exc)}") from exc
    finally:
        if owns_client:
            http.close()
    return True
