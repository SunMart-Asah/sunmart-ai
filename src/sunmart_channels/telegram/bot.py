"""Thin Telegram bot adapter sharing `ask_agent` orchestrator with Web."""
from __future__ import annotations

import os
import time
from typing import Any

import httpx
from dotenv import load_dotenv

from sunmart_agent.orchestrator import ask_agent
from sunmart_api.services.chat_store import (
    clear_chat_history,
    fetch_chat_history,
    save_chat_exchange,
)
from sunmart_api.services.forecast import REPO_ROOT, load_config

TELEGRAM_API_BASE = "https://api.telegram.org"
TELEGRAM_MAX_LEN = 4000


def allowed_chat_ids() -> set[str]:
    """Return authorized Telegram chat IDs from TELEGRAM_ALLOWED_CHAT_IDS."""
    raw = os.getenv("TELEGRAM_ALLOWED_CHAT_IDS", "")
    return {part.strip() for part in raw.split(",") if part.strip()}


def is_chat_authorized(chat_id: int | str) -> bool:
    """Only explicitly allowlisted Telegram chat IDs can read Sun Mart store data."""
    return str(chat_id) in allowed_chat_ids()


def truncate_telegram_text(text: str, limit: int = TELEGRAM_MAX_LEN) -> str:
    """Safely trim replies below Telegram's 4096-character limit."""
    clean = text.strip()
    if len(clean) <= limit:
        return clean
    return clean[: limit - 25].rstrip() + "\n\n[jawaban diringkas]"


def send_telegram_message(
    chat_id: int | str,
    text: str,
    client: httpx.Client | None = None,
) -> bool:
    """Send plain-text message via Telegram Bot API (`sendMessage`)."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        return False

    owns_client = client is None
    http = client or httpx.Client(timeout=15.0)
    try:
        resp = http.post(
            f"{TELEGRAM_API_BASE}/bot{token}/sendMessage",
            json={"chat_id": int(chat_id) if str(chat_id).lstrip("-").isdigit() else chat_id, "text": text},
        )
        resp.raise_for_status()
        return True
    finally:
        if owns_client:
            http.close()


def handle_telegram_update(
    update: dict[str, Any],
    cfg: dict[str, Any] | None = None,
    client: httpx.Client | None = None,
    send_reply: bool = True,
) -> dict[str, Any]:
    """Process one Telegram Update object with chat_id authorization and shared orchestrator."""
    msg = update.get("message") or update.get("edited_message") or {}
    chat = msg.get("chat") or {}
    text = str(msg.get("text") or "").strip()
    if not chat or "id" not in chat or not text:
        return {"handled": False, "reason": "no_text_message"}

    chat_id = str(chat["id"])
    cmd = text.split()[0].split("@")[0].lower()

    if cmd == "/myid":
        reply = f"ID Telegram kamu: {chat_id}"
        authorized = is_chat_authorized(chat_id)
        if not authorized:
            reply += "\n(Status: belum terdaftar. Berikan ID ini ke pemilik/admin Sun Mart.)"
        if send_reply:
            send_telegram_message(chat_id, reply, client=client)
        return {"handled": True, "authorized": authorized, "chat_id": chat_id, "reply": reply}

    if not is_chat_authorized(chat_id):
        reply = (
            f"Maaf, akses ditolak. chat_id {chat_id} belum terdaftar untuk mengakses data Sun Mart. "
            "Hubungi pemilik/admin untuk mendaftarkan ID kamu."
        )
        if send_reply:
            send_telegram_message(chat_id, reply, client=client)
        return {"handled": True, "authorized": False, "chat_id": chat_id, "reply": reply}

    if cmd == "/start":
        reply = (
            "Halo! Saya asisten AI Sun Mart.\n"
            "Tanyakan stok produk, perkiraan permintaan 7 hari, prioritas restock, atau arti status/flags.\n"
            "Perintah: /reset untuk memulai obrolan baru, /myid untuk cek ID."
        )
        if send_reply:
            send_telegram_message(chat_id, reply, client=client)
        return {"handled": True, "authorized": True, "chat_id": chat_id, "reply": reply}

    if cmd == "/reset":
        try:
            clear_chat_history("telegram", chat_id, strict=False, client=client)
        except RuntimeError:
            pass
        reply = "Riwayat obrolan direset. Silakan ajukan pertanyaan baru seputar Sun Mart."
        if send_reply:
            send_telegram_message(chat_id, reply, client=client)
        return {"handled": True, "authorized": True, "chat_id": chat_id, "reply": reply}

    try:
        history = fetch_chat_history("telegram", chat_id, limit=8, strict=False, client=client)
    except RuntimeError:
        history = []

    agent_res = ask_agent(text, history=history, cfg=cfg, client=client)
    reply = truncate_telegram_text(agent_res["reply"])

    try:
        save_chat_exchange("telegram", chat_id, text, reply, client=client)
    except RuntimeError:
        pass

    if send_reply:
        send_telegram_message(chat_id, reply, client=client)

    return {
        "handled": True,
        "authorized": True,
        "chat_id": chat_id,
        "reply": reply,
        "tools_used": agent_res["tools_used"],
        "fallback_used": agent_res["fallback_used"],
    }


def run_polling() -> None:
    """Simple long-polling runner for local testing without a public HTTPS webhook URL."""
    load_dotenv(REPO_ROOT / ".env")
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN belum diisi di .env")

    cfg = load_config()
    offset = 0
    print("Telegram bot polling aktif (Ctrl+C untuk berhenti)...")
    with httpx.Client(timeout=35.0) as http:
        while True:
            try:
                resp = http.get(
                    f"{TELEGRAM_API_BASE}/bot{token}/getUpdates",
                    params={"timeout": 25, "offset": offset},
                )
                resp.raise_for_status()
                for update in resp.json().get("result", []):
                    offset = max(offset, int(update["update_id"]) + 1)
                    handle_telegram_update(update, cfg=cfg, client=http, send_reply=True)
            except KeyboardInterrupt:
                break
            except Exception as exc:
                print(f"[polling warning] {exc}")
                time.sleep(3)


if __name__ == "__main__":
    run_polling()
