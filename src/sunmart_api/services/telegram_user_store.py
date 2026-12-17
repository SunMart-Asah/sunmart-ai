"""Supabase + .env role store and short-lived cache for Telegram user authorization."""
from __future__ import annotations

import re
import threading
import time
from typing import Any, Literal

import httpx

from sunmart_api.config import telegram_admin_chat_ids, telegram_allowed_chat_ids
from sunmart_api.services.supabase_client import (
    SupabaseConfigError,
    http_error_detail,
    supabase_headers,
    supabase_settings,
)

TelegramRole = Literal["admin", "user"]
USERS_CACHE_TTL_SECONDS = 60.0

_CHAT_ID_RE = re.compile(r"^-?\d{1,20}$")
_CACHE_LOCK = threading.Lock()
_DB_USERS_CACHE: dict[tuple[str, str], tuple[float, list[dict[str, Any]]]] = {}


def clear_telegram_users_cache() -> None:
    """Clear in-memory cached Telegram user roles (used after mutations and in tests)."""
    with _CACHE_LOCK:
        _DB_USERS_CACHE.clear()


def validate_chat_id(raw: str | int) -> str:
    """Normalize and validate numeric Telegram chat ID (user or negative group ID)."""
    cleaned = str(raw or "").strip()
    if not _CHAT_ID_RE.fullmatch(cleaned):
        raise ValueError("chat_id harus berupa angka ID Telegram yang valid (mis. 6832528891).")
    return cleaned


def normalize_telegram_role(raw: str | None) -> TelegramRole:
    """Validate and normalize role input into `'admin'` or `'user'`."""
    cleaned = str(raw or "").strip().lower()
    if cleaned == "admin":
        return "admin"
    if cleaned in {"user", "pengguna", "staf", "staff"}:
        return "user"
    raise ValueError("role harus 'admin' atau 'user'.")


def fetch_db_telegram_users(
    strict: bool = False,
    use_cache: bool = True,
    client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    """Load `public.telegram_users` rows from Supabase with TTL cache and safe fallback."""
    url, key = supabase_settings()
    if not url or not key:
        if strict:
            raise SupabaseConfigError("Penyimpanan database belum dikonfigurasi.")
        return []

    cache_key = (url, key)
    now = time.monotonic()
    stale_rows: list[dict[str, Any]] | None = None
    if use_cache:
        with _CACHE_LOCK:
            cached = _DB_USERS_CACHE.get(cache_key)
            if cached:
                stale_rows = list(cached[1])
                if (now - cached[0]) < USERS_CACHE_TTL_SECONDS:
                    return stale_rows

    owns_client = client is None
    http = client or httpx.Client(timeout=10.0)
    try:
        resp = http.get(
            f"{url}/rest/v1/telegram_users",
            params={
                "select": "chat_id,role,label,added_by,created_at",
                "order": "created_at.asc,chat_id.asc",
            },
            headers=supabase_headers(key),
        )
        resp.raise_for_status()
        raw_rows: list[dict[str, Any]] = resp.json()
    except httpx.HTTPError as exc:
        if not strict:
            return stale_rows if stale_rows is not None else []
        raise RuntimeError(f"Gagal membaca daftar user Telegram dari Supabase: {http_error_detail(exc)}") from exc
    finally:
        if owns_client:
            http.close()

    rows = [
        {
            "chat_id": str(r["chat_id"]).strip(),
            "role": "admin" if str(r.get("role")) == "admin" else "user",
            "label": r.get("label"),
            "added_by": r.get("added_by"),
            "created_at": r.get("created_at"),
        }
        for r in raw_rows
        if str(r.get("chat_id") or "").strip()
    ]
    with _CACHE_LOCK:
        _DB_USERS_CACHE[cache_key] = (time.monotonic(), rows)
    return list(rows)


def resolve_telegram_access(client: httpx.Client | None = None) -> tuple[set[str], set[str]]:
    """Return `(allowed_ids, admin_ids)` merging `.env` root IDs and Supabase `telegram_users`."""
    env_allowed = telegram_allowed_chat_ids()
    env_admins = telegram_admin_chat_ids()
    db_rows = fetch_db_telegram_users(strict=False, use_cache=True, client=client)

    allowed = set(env_allowed)
    admins = set(env_admins)
    for row in db_rows:
        cid = row["chat_id"]
        allowed.add(cid)
        if row["role"] == "admin":
            admins.add(cid)
    return allowed, admins


def list_telegram_users(
    client: httpx.Client | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    """List combined `.env` bootstrap users and Supabase-persisted `telegram_users`."""
    url, key = supabase_settings()
    configured = bool(url and key)
    db_rows = fetch_db_telegram_users(strict=strict, use_cache=False, client=client) if configured else []

    env_allowed = telegram_allowed_chat_ids()
    env_admins = telegram_admin_chat_ids()
    by_id: dict[str, dict[str, Any]] = {}

    for cid in sorted(env_allowed | env_admins):
        by_id[cid] = {
            "chat_id": cid,
            "role": "admin" if cid in env_admins else "user",
            "label": "Admin Utama (.env)" if cid in env_admins else "User (.env)",
            "source": "env",
            "added_by": "env",
            "created_at": None,
        }

    for row in db_rows:
        cid = row["chat_id"]
        if cid in by_id:
            by_id[cid] = {
                **row,
                "role": "admin" if (cid in env_admins or row["role"] == "admin") else "user",
                "label": row.get("label") or by_id[cid]["label"],
                "source": "env+db",
            }
        else:
            by_id[cid] = {**row, "source": "db"}

    items = sorted(by_id.values(), key=lambda r: (0 if r["role"] == "admin" else 1, r["chat_id"]))
    return {"supabase_configured": configured, "total": len(items), "items": items}


def upsert_telegram_user(
    chat_id: str | int,
    role: str,
    label: str | None = None,
    added_by: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Insert or update a Telegram user role in Supabase and invalidate cache."""
    cid = validate_chat_id(chat_id)
    norm_role = normalize_telegram_role(role)
    if cid in telegram_admin_chat_ids() and norm_role != "admin":
        raise ValueError("Admin utama dari konfigurasi server (.env) tidak dapat diturunkan menjadi user.")

    url, key = supabase_settings()
    if not url or not key:
        raise SupabaseConfigError("Penyimpanan database belum dikonfigurasi.")

    clean_label = str(label).strip()[:80] if label and str(label).strip() else None
    payload = {
        "chat_id": cid,
        "role": norm_role,
        "label": clean_label,
        "added_by": str(added_by).strip() if added_by else None,
    }

    owns_client = client is None
    http = client or httpx.Client(timeout=10.0)
    try:
        resp = http.post(
            f"{url}/rest/v1/telegram_users",
            params={"on_conflict": "chat_id"},
            headers=supabase_headers(key, {"Prefer": "resolution=merge-duplicates,return=representation"}),
            json=payload,
        )
        resp.raise_for_status()
        rows = resp.json()
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Gagal menyimpan user Telegram ke Supabase: {http_error_detail(exc)}") from exc
    finally:
        if owns_client:
            http.close()

    clear_telegram_users_cache()
    saved = rows[0] if rows else payload
    return {
        "chat_id": str(saved["chat_id"]),
        "role": saved["role"],
        "label": saved.get("label"),
        "added_by": saved.get("added_by"),
        "created_at": saved.get("created_at"),
    }


def delete_telegram_user(
    chat_id: str | int,
    actor_chat_id: str | None = None,
    client: httpx.Client | None = None,
) -> bool:
    """Remove a DB-managed Telegram user. Root `.env` IDs and actor's own ID are protected."""
    cid = validate_chat_id(chat_id)
    if actor_chat_id and str(actor_chat_id).strip() == cid:
        raise ValueError("Tidak dapat menghapus akses chat_id milik sendiri.")
    if cid in telegram_allowed_chat_ids() or cid in telegram_admin_chat_ids():
        raise ValueError("chat_id ini terdaftar di konfigurasi .env server sehingga tidak dapat dihapus dari sini.")

    url, key = supabase_settings()
    if not url or not key:
        raise SupabaseConfigError("Penyimpanan database belum dikonfigurasi.")

    owns_client = client is None
    http = client or httpx.Client(timeout=10.0)
    try:
        resp = http.delete(
            f"{url}/rest/v1/telegram_users",
            params={"chat_id": f"eq.{cid}"},
            headers=supabase_headers(key, {"Prefer": "return=representation"}),
        )
        resp.raise_for_status()
        deleted_rows = resp.json()
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Gagal menghapus user Telegram dari Supabase: {http_error_detail(exc)}") from exc
    finally:
        if owns_client:
            http.close()

    clear_telegram_users_cache()
    return bool(deleted_rows)
