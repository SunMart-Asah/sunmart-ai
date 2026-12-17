"""Admin agent tool for managing allowed Telegram users and roles in Supabase."""
from __future__ import annotations

from typing import Any

import httpx

from sunmart_api.config import telegram_bot_token
from sunmart_api.services.supabase_client import SupabaseConfigError
from sunmart_api.services.telegram_user_store import (
    delete_telegram_user,
    list_telegram_users,
    upsert_telegram_user,
)

TELEGRAM_USERS_DECLARATION: dict[str, Any] = {
    "name": "manage_telegram_users",
    "description": (
        "Khusus admin Telegram: lihat, tambah/ubah peran, atau hapus akses chat_id Telegram pada database. "
        "PENTING: Jika action='add' dan admin belum menyebut peran ('admin' atau 'user'), JANGAN panggil tool ini "
        "dulu—tanyakan kepada admin apakah chat_id tersebut ingin didaftarkan sebagai 'user' atau 'admin'."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "action": {
                "type": "STRING",
                "enum": ["list", "add", "remove"],
                "description": "'list' melihat semua user, 'add' menambah/mengubah role, 'remove' mencabut akses.",
            },
            "chat_id": {"type": "STRING", "description": "Angka chat ID Telegram target (wajib untuk add/remove)."},
            "role": {
                "type": "STRING",
                "enum": ["user", "admin"],
                "description": "Peran untuk action='add': wajib ditanyakan ke admin bila belum jelas ('user' atau 'admin').",
            },
            "label": {"type": "STRING", "description": "Catatan nama/jabatan staf (opsional)."},
        },
    },
}


def manage_telegram_users(
    action: str = "list",
    chat_id: str | None = None,
    role: str | None = None,
    label: str | None = None,
    actor_chat_id: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """List, upsert, or delete Supabase-backed Telegram user authorizations."""
    act = (action or "list").strip().lower()
    try:
        if act == "list":
            return list_telegram_users(client=client, strict=False)
        if act == "add":
            if not chat_id or not str(chat_id).strip():
                return {"error": "Sertakan chat_id Telegram yang ingin ditambahkan."}
            if not role or not str(role).strip():
                return {
                    "needs_role": True,
                    "error": "Peran belum dipilih. Tanyakan dulu apakah didaftarkan sebagai 'user' atau 'admin'.",
                }
            saved = upsert_telegram_user(
                chat_id=chat_id,
                role=role,
                label=label,
                added_by=actor_chat_id,
                client=client,
            )
            if telegram_bot_token():
                from sunmart_channels.telegram.bot import sync_telegram_commands

                sync_telegram_commands(client=client)
            return {"saved": True, "user": saved}
        if act == "remove":
            if not chat_id or not str(chat_id).strip():
                return {"error": "Sertakan chat_id Telegram yang ingin dihapus."}
            deleted = delete_telegram_user(chat_id=chat_id, actor_chat_id=actor_chat_id, client=client)
            if not deleted:
                return {"deleted": False, "error": f"chat_id {chat_id} tidak ditemukan di database."}
            if telegram_bot_token():
                from sunmart_channels.telegram.bot import sync_telegram_commands

                sync_telegram_commands(client=client)
            return {"deleted": True, "chat_id": str(chat_id).strip()}
        return {"error": "action harus 'list', 'add', atau 'remove'."}
    except (ValueError, SupabaseConfigError, RuntimeError) as exc:
        return {"error": str(exc)}
