"""Thin Telegram bot adapter sharing `ask_agent` orchestrator with Web."""
from __future__ import annotations

from collections import deque
from datetime import date
import logging
import threading
import time
from typing import Any

import httpx
from dotenv import load_dotenv

from sunmart_agent.orchestrator import ask_agent
from sunmart_agent.tools.export import format_export_caption
from sunmart_api.config import REPO_ROOT, load_yaml_config, telegram_bot_token
from sunmart_api.services.chat_store import (
    clear_chat_history,
    fetch_chat_history,
    save_chat_exchange,
)
from sunmart_api.services.excel_export import generate_restock_export
from sunmart_api.services.forecast_sync import (
    _SYNC_LOCK,
    format_sync_summary_text,
    sync_and_run_forecast,
)
from sunmart_api.services.scheduler import (
    format_schedule_text,
    get_schedule_status,
    update_schedule,
)
from sunmart_api.services.supabase_client import SupabaseConfigError
from sunmart_api.services.telegram_user_store import (
    delete_telegram_user,
    list_telegram_users,
    normalize_telegram_role,
    resolve_telegram_access,
    upsert_telegram_user,
    validate_chat_id,
)

TELEGRAM_API_BASE = "https://api.telegram.org"
TELEGRAM_MAX_LEN = 4000
_PENDING_LABEL_TTL_SECONDS = 600.0
_PENDING_LOCK = threading.Lock()
_PENDING_USER_LABELS: dict[tuple[str, str], tuple[float, str]] = {}
_SEEN_UPDATES_LOCK = threading.Lock()
_SEEN_UPDATE_IDS: deque[int] = deque(maxlen=500)
logger = logging.getLogger(__name__)


def clear_seen_updates() -> None:
    """Clear recent Telegram update_id deduplication cache (useful in tests)."""
    with _SEEN_UPDATES_LOCK:
        _SEEN_UPDATE_IDS.clear()


def _mark_update_seen(update_id: Any) -> bool:
    """Return True if this Telegram update_id was already seen (duplicate webhook retry)."""
    if update_id is None:
        return False
    try:
        uid = int(update_id)
    except (TypeError, ValueError):
        return False
    with _SEEN_UPDATES_LOCK:
        if uid in _SEEN_UPDATE_IDS:
            return True
        _SEEN_UPDATE_IDS.append(uid)
        return False

PUBLIC_BOT_COMMANDS: list[dict[str, str]] = [
    {"command": "start", "description": "Mulai dan cek ringkasan asisten Sun Mart"},
    {"command": "help", "description": "Panduan perintah dan contoh pertanyaan"},
    {"command": "export", "description": "Unduh laporan Excel (.xlsx) restock & forecast"},
    {"command": "reset", "description": "Mulai obrolan baru dan hapus riwayat chat"},
    {"command": "myid", "description": "Cek chat ID Telegram kamu"},
]

ADMIN_ONLY_BOT_COMMANDS: list[dict[str, str]] = [
    {"command": "sync_forecast", "description": "Tarik penjualan terbaru & hitung forecast"},
    {"command": "schedule", "description": "Lihat atau atur jadwal auto-forecast WIB"},
    {"command": "adduser", "description": "Tambah user/admin Telegram berdasarkan chat ID"},
    {"command": "listusers", "description": "Lihat daftar chat ID Telegram terdaftar"},
    {"command": "deluser", "description": "Hapus akses chat ID Telegram dari database"},
]


def allowed_chat_ids(client: httpx.Client | None = None) -> set[str]:
    """Return authorized Telegram chat IDs combining `.env` and Supabase `telegram_users`."""
    allowed, _ = resolve_telegram_access(client=client)
    return allowed


def is_chat_authorized(chat_id: int | str, client: httpx.Client | None = None) -> bool:
    """Only explicitly allowlisted (`.env` + Supabase) chat IDs can read Sun Mart store data."""
    return str(chat_id) in allowed_chat_ids(client=client)


def is_chat_admin(chat_id: int | str, client: httpx.Client | None = None) -> bool:
    """Return True if chat_id is authorized with admin role via `.env` or Supabase."""
    cid = str(chat_id)
    allowed, admins = resolve_telegram_access(client=client)
    return cid in allowed and cid in admins


def notify_telegram_admins(text: str, client: httpx.Client | None = None) -> int:
    """Send a notification message to every configured/DB-registered Telegram admin chat ID."""
    token = telegram_bot_token()
    _, admins = resolve_telegram_access(client=client)
    admin_ids = sorted(admins)
    if not token or not admin_ids:
        return 0
    msg = truncate_telegram_text(text)
    sent = 0
    for cid in admin_ids:
        try:
            if send_telegram_message(cid, msg, client=client):
                sent += 1
        except httpx.HTTPError:
            continue
    return sent


def sync_telegram_commands(client: httpx.Client | None = None) -> dict[str, Any]:
    """Register `/` autocomplete command menus in Telegram (`default` + admin `chat` scopes)."""
    token = telegram_bot_token()
    if not token:
        return {"synced": False, "default_set": False, "admin_chats_set": 0}

    allowed, admin_ids = resolve_telegram_access(client=client)
    non_admin_ids = allowed - admin_ids
    owns_client = client is None
    http = client or httpx.Client(timeout=10.0)
    default_set = False
    admin_chats_set = 0
    try:
        try:
            resp = http.post(
                f"{TELEGRAM_API_BASE}/bot{token}/setMyCommands",
                json={"commands": PUBLIC_BOT_COMMANDS, "scope": {"type": "default"}},
            )
            resp.raise_for_status()
            default_set = True
        except httpx.HTTPError:
            default_set = False

        admin_commands = [*PUBLIC_BOT_COMMANDS, *ADMIN_ONLY_BOT_COMMANDS]
        for cid in sorted(admin_ids):
            target = int(cid) if cid.lstrip("-").isdigit() else cid
            try:
                resp = http.post(
                    f"{TELEGRAM_API_BASE}/bot{token}/setMyCommands",
                    json={"commands": admin_commands, "scope": {"type": "chat", "chat_id": target}},
                )
                resp.raise_for_status()
                admin_chats_set += 1
            except httpx.HTTPError:
                continue

        for cid in sorted(non_admin_ids):
            target = int(cid) if cid.lstrip("-").isdigit() else cid
            try:
                http.post(
                    f"{TELEGRAM_API_BASE}/bot{token}/deleteMyCommands",
                    json={"scope": {"type": "chat", "chat_id": target}},
                )
            except httpx.HTTPError:
                continue
    finally:
        if owns_client:
            http.close()

    return {"synced": default_set, "default_set": default_set, "admin_chats_set": admin_chats_set}


def _parse_hhmm(raw: str) -> tuple[int, int]:
    cleaned = raw.strip().replace(".", ":")
    if ":" in cleaned:
        h_str, m_str = cleaned.split(":", 1)
        if not (h_str.isdigit() and m_str.isdigit()):
            raise ValueError("Jam harus format HH:MM (mis. 06:00)")
        return int(h_str), int(m_str)
    if cleaned.isdigit():
        return int(cleaned), 0
    raise ValueError("Jam harus format HH:MM (mis. 06:00)")


def _handle_schedule_command(tokens: list[str]) -> str:
    if len(tokens) == 1:
        return format_schedule_text(get_schedule_status())

    sub = tokens[1].lower()
    if sub in {"off", "nonaktif", "matikan"}:
        return format_schedule_text(update_schedule(enabled=False))
    if sub in {"on", "aktif", "nyalakan"}:
        return format_schedule_text(update_schedule(enabled=True))

    try:
        if sub in {"daily", "harian"}:
            if len(tokens) < 3:
                raise ValueError("Sertakan jam WIB, misal: /schedule daily 05:30")
            hour, minute = _parse_hhmm(tokens[2])
            return format_schedule_text(
                update_schedule(enabled=True, frequency="daily", hour=hour, minute=minute)
            )
        if sub in {"weekly", "mingguan"}:
            if len(tokens) < 4:
                raise ValueError("Sertakan hari dan jam WIB, misal: /schedule weekly mon 06:00")
            hour, minute = _parse_hhmm(tokens[3])
            return format_schedule_text(
                update_schedule(
                    enabled=True,
                    frequency="weekly",
                    day_of_week=tokens[2],
                    hour=hour,
                    minute=minute,
                )
            )
    except ValueError as exc:
        return f"Format jadwal tidak valid: {exc}"

    return "Perintah jadwal tidak dikenali.\nContoh: /schedule | /schedule weekly mon 06:00 | /schedule daily 05:30 | /schedule off | /schedule on"


def _parse_sync_target_date(tokens: list[str]) -> date | None:
    if len(tokens) < 2:
        return None
    return date.fromisoformat(tokens[1].strip())


def _run_sync_and_notify(
    chat_id: str,
    target_date: date | None,
    cfg: dict[str, Any] | None,
    model_bundle: dict[str, Any] | None,
    client: httpx.Client | None,
) -> None:
    try:
        summary = sync_and_run_forecast(
            as_of_date=target_date,
            cfg=cfg,
            model_bundle=model_bundle,
            client=client,
        )
        msg = truncate_telegram_text(format_sync_summary_text(summary, trigger_label="Manual Telegram"))
    except (ValueError, RuntimeError) as exc:
        msg = f"Sinkronisasi forecast gagal: {exc}"
    except Exception as exc:
        logger.error("Error tak terduga saat /sync_forecast latar belakang: %s", exc)
        msg = f"Sinkronisasi forecast gagal: {exc}"

    try:
        send_telegram_message(chat_id, msg, client=client)
    except Exception as exc:
        logger.error("Gagal mengirim hasil /sync_forecast ke Telegram (%s): %s", chat_id, exc)


def _handle_sync_command(
    tokens: list[str],
    cfg: dict[str, Any] | None,
    model_bundle: dict[str, Any] | None,
    client: httpx.Client | None,
    chat_id: str | None = None,
    run_async: bool = False,
) -> str:
    try:
        target_date = _parse_sync_target_date(tokens)
    except ValueError:
        return "Format tanggal salah. Gunakan YYYY-MM-DD (mis. /sync_forecast 2026-12-16)."

    if _SYNC_LOCK.locked():
        return "Sinkronisasi forecast sedang berjalan. Tunggu hingga selesai sebelum memulai lagi."

    if run_async and chat_id:
        worker = threading.Thread(
            target=_run_sync_and_notify,
            args=(chat_id, target_date, cfg, model_bundle, client),
            daemon=True,
        )
        worker.start()
        return "Sinkronisasi forecast dimulai di latar belakang. Ringkasan hasil akan dikirim setelah selesai."

    try:
        summary = sync_and_run_forecast(
            as_of_date=target_date,
            cfg=cfg,
            model_bundle=model_bundle,
            client=client,
        )
    except (ValueError, RuntimeError) as exc:
        return f"Sinkronisasi forecast gagal: {exc}"
    return format_sync_summary_text(summary, trigger_label="Manual Telegram")


def truncate_telegram_text(text: str, limit: int = TELEGRAM_MAX_LEN) -> str:
    """Safely trim replies below Telegram's 4096-character limit."""
    clean = text.strip()
    if len(clean) <= limit:
        return clean
    return clean[: limit - 25].rstrip() + "\n\n[jawaban diringkas]"


def _store_pending_label(actor_id: str, target_id: str, label: str | None) -> None:
    if not label:
        return
    with _PENDING_LOCK:
        _PENDING_USER_LABELS[(actor_id, target_id)] = (time.monotonic(), label)


def _pop_pending_label(actor_id: str, target_id: str) -> str | None:
    with _PENDING_LOCK:
        entry = _PENDING_USER_LABELS.pop((actor_id, target_id), None)
    if not entry:
        return None
    ts, label = entry
    return label if (time.monotonic() - ts) <= _PENDING_LABEL_TTL_SECONDS else None


def _handle_listusers_command(client: httpx.Client | None) -> str:
    res = list_telegram_users(client=client, strict=False)
    items = res["items"]
    lines = [f"Daftar User Telegram ({res['total']} terdaftar):"]
    if not res["supabase_configured"]:
        lines.append("(Database belum dikonfigurasi; hanya menampilkan daftar .env)")
    for idx, it in enumerate(items, start=1):
        label_txt = f" | {it['label']}" if it.get("label") else ""
        lines.append(f"{idx}. {it['chat_id']} | role: {it['role']}{label_txt} [{it['source']}]")
    return "\n".join(lines)


def _handle_adduser_command(
    tokens: list[str],
    actor_chat_id: str,
    client: httpx.Client | None,
) -> tuple[str, dict[str, Any] | None]:
    if len(tokens) < 2:
        return (
            "Format: /adduser <chat_id> <user|admin> [label]\n"
            "Atau kirim /adduser <chat_id> [label] untuk memilih role via tombol.",
            None,
        )
    try:
        target_id = validate_chat_id(tokens[1])
    except ValueError as exc:
        return f"chat_id tidak valid: {exc}", None

    role_token = tokens[2].lower() if len(tokens) >= 3 else ""
    if role_token in {"admin", "user", "pengguna", "staf", "staff"}:
        label = " ".join(tokens[3:]).strip() or None
        try:
            saved = upsert_telegram_user(
                chat_id=target_id,
                role=normalize_telegram_role(role_token),
                label=label,
                added_by=actor_chat_id,
                client=client,
            )
            sync_telegram_commands(client=client)
        except (ValueError, SupabaseConfigError, RuntimeError) as exc:
            return f"Gagal menyimpan user Telegram: {exc}", None
        lbl = f" ({saved['label']})" if saved.get("label") else ""
        return f"Berhasil: chat_id {saved['chat_id']}{lbl} terdaftar sebagai {saved['role']}.", None

    # Role omitted -> ask admin with inline keyboard buttons
    pending_label = " ".join(tokens[2:]).strip() or None
    _store_pending_label(actor_chat_id, target_id, pending_label)
    lbl_line = f"\nLabel: {pending_label}" if pending_label else ""
    prompt = f"Pilih peran akses untuk chat_id {target_id}:{lbl_line}"
    markup = {
        "inline_keyboard": [
            [
                {"text": "Jadikan User", "callback_data": f"adduser:{target_id}:user"},
                {"text": "Jadikan Admin", "callback_data": f"adduser:{target_id}:admin"},
            ],
            [{"text": "Batal", "callback_data": f"adduser:{target_id}:cancel"}],
        ]
    }
    return prompt, markup


def _handle_deluser_command(
    tokens: list[str],
    actor_chat_id: str,
    client: httpx.Client | None,
) -> str:
    if len(tokens) < 2:
        return "Format: /deluser <chat_id>"
    try:
        deleted = delete_telegram_user(tokens[1], actor_chat_id=actor_chat_id, client=client)
        if deleted:
            sync_telegram_commands(client=client)
            return f"Akses chat_id {tokens[1].strip()} berhasil dihapus."
        return f"chat_id {tokens[1].strip()} tidak ditemukan di database."
    except (ValueError, SupabaseConfigError, RuntimeError) as exc:
        return f"Gagal menghapus user: {exc}"


def _tg_chat_target(chat_id: int | str) -> int | str:
    return int(chat_id) if str(chat_id).lstrip("-").isdigit() else chat_id


def send_telegram_message(
    chat_id: int | str,
    text: str,
    client: httpx.Client | None = None,
    reply_markup: dict[str, Any] | None = None,
) -> bool:
    """Send plain-text message via Telegram Bot API (`sendMessage`), optionally with inline keyboard."""
    token = telegram_bot_token()
    if not token:
        return False

    payload: dict[str, Any] = {"chat_id": _tg_chat_target(chat_id), "text": text}
    if reply_markup is not None:
        payload["reply_markup"] = reply_markup

    owns_client = client is None
    http = client or httpx.Client(timeout=15.0)
    try:
        resp = http.post(f"{TELEGRAM_API_BASE}/bot{token}/sendMessage", json=payload)
        resp.raise_for_status()
        return True
    finally:
        if owns_client:
            http.close()


def send_telegram_document(
    chat_id: int | str,
    filename: str,
    file_bytes: bytes,
    caption: str | None = None,
    client: httpx.Client | None = None,
) -> bool:
    """Upload a `.xlsx` (or binary document) directly into a Telegram chat via `sendDocument`."""
    token = telegram_bot_token()
    if not token:
        return False

    data: dict[str, Any] = {"chat_id": str(_tg_chat_target(chat_id))}
    if caption:
        data["caption"] = caption[:1000]
    files = {
        "document": (
            filename,
            file_bytes,
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    }

    owns_client = client is None
    http = client or httpx.Client(timeout=30.0)
    try:
        resp = http.post(f"{TELEGRAM_API_BASE}/bot{token}/sendDocument", data=data, files=files)
        resp.raise_for_status()
        return True
    finally:
        if owns_client:
            http.close()


def _answer_callback_query(
    callback_query_id: str,
    text: str | None = None,
    client: httpx.Client | None = None,
) -> None:
    token = telegram_bot_token()
    if not token or not callback_query_id:
        return
    owns_client = client is None
    http = client or httpx.Client(timeout=10.0)
    try:
        payload: dict[str, Any] = {"callback_query_id": callback_query_id}
        if text:
            payload["text"] = text
        http.post(f"{TELEGRAM_API_BASE}/bot{token}/answerCallbackQuery", json=payload)
    except httpx.HTTPError:
        pass
    finally:
        if owns_client:
            http.close()


def _edit_telegram_message_text(
    chat_id: int | str,
    message_id: int | None,
    text: str,
    client: httpx.Client | None = None,
) -> None:
    token = telegram_bot_token()
    if not token:
        return
    if message_id is None:
        send_telegram_message(chat_id, text, client=client)
        return
    owns_client = client is None
    http = client or httpx.Client(timeout=10.0)
    try:
        resp = http.post(
            f"{TELEGRAM_API_BASE}/bot{token}/editMessageText",
            json={"chat_id": _tg_chat_target(chat_id), "message_id": message_id, "text": text},
        )
        resp.raise_for_status()
    except httpx.HTTPError:
        send_telegram_message(chat_id, text, client=client)
    finally:
        if owns_client:
            http.close()


def _handle_callback_query(
    cb: dict[str, Any],
    client: httpx.Client | None = None,
    send_reply: bool = True,
) -> dict[str, Any]:
    cb_id = str(cb.get("id") or "")
    data = str(cb.get("data") or "")
    msg = cb.get("message") or {}
    chat = msg.get("chat") or {}
    chat_id = str(chat.get("id") or "")
    actor_id = str((cb.get("from") or {}).get("id") or chat_id)
    message_id = msg.get("message_id")

    if not actor_id or not is_chat_admin(actor_id, client=client):
        if send_reply:
            _answer_callback_query(cb_id, "Khusus admin Sun Mart terdaftar.", client=client)
        return {"handled": True, "authorized": False, "is_admin": False, "chat_id": chat_id}

    if data.startswith("adduser:"):
        parts = data.split(":", 2)
        if len(parts) == 3:
            _, target_id, choice = parts
            label = _pop_pending_label(actor_id, target_id)
            if choice == "cancel":
                reply = f"Penambahan user {target_id} dibatalkan."
            else:
                try:
                    saved = upsert_telegram_user(
                        chat_id=target_id,
                        role=normalize_telegram_role(choice),
                        label=label,
                        added_by=actor_id,
                        client=client,
                    )
                    sync_telegram_commands(client=client)
                    lbl = f" ({saved['label']})" if saved.get("label") else ""
                    reply = f"Berhasil: chat_id {saved['chat_id']}{lbl} terdaftar sebagai {saved['role']}."
                except (ValueError, SupabaseConfigError, RuntimeError) as exc:
                    reply = f"Gagal menyimpan user Telegram: {exc}"
            if send_reply:
                _answer_callback_query(cb_id, "Selesai", client=client)
                _edit_telegram_message_text(chat_id or actor_id, message_id, reply, client=client)
            return {"handled": True, "authorized": True, "is_admin": True, "chat_id": chat_id or actor_id, "reply": reply}

    if send_reply:
        _answer_callback_query(cb_id, "Aksi tidak dikenali.", client=client)
    return {"handled": False, "reason": "unknown_callback"}


def build_telegram_help_text(is_admin: bool = False) -> str:
    """Build user-friendly plain-text Telegram help guide scoped to user vs admin role."""
    lines = [
        "Panduan Asisten AI Sun Mart",
        "",
        "Perintah Umum:",
        "- /help : Tampilkan panduan perintah dan contoh pertanyaan",
        "- /export [prioritas] [YYYY-MM-DD] : Unduh file Excel (.xlsx) 2 sheet",
        "- /reset : Mulai obrolan baru (hapus riwayat chat)",
        "- /myid : Cek ID Telegram kamu",
        "",
        "Contoh Pertanyaan Langsung (bahasa biasa):",
        "- Produk apa yang stoknya menipis atau minus?",
        "- Barang apa yang paling laris atau paling jarang terjual?",
        "- Barang apa saja yang kritis dan harus segera direstock?",
        "- Simulasikan restock jika lead time 4 hari / service level 95%",
        "- Apa arti status Cek manual atau flag stock_unreliable?",
    ]
    if is_admin:
        lines.extend([
            "",
            "Perintah Khusus Admin:",
            "- /sync_forecast : Tarik penjualan terbaru & hitung ulang forecast",
            "- /sync_forecast YYYY-MM-DD : Forecast mundur per as_of_date tertentu",
            "- /schedule : Cek jadwal auto-forecast aktif (default Senin 06:00 WIB)",
            "- /schedule weekly <hari> <HH:MM> : Jadwal mingguan (mis. /schedule weekly rabu 07:30)",
            "- /schedule daily <HH:MM> : Jadwal harian (mis. /schedule daily 05:30)",
            "- /schedule off atau /schedule on : Matikan / aktifkan jadwal otomatis",
            "- /adduser <chat_id> [user|admin] [label] : Tambah user/admin (tanya via tombol bila role kosong)",
            "- /listusers : Lihat daftar chat ID Telegram terdaftar",
            "- /deluser <chat_id> : Cabut akses user Telegram",
            "(Bisa juga lewat chat biasa, mis. 'Ubah jadwal forecast ke tiap Rabu jam 07:30' atau 'Tambahkan chat ID 987654321'.)",
        ])
    return "\n".join(lines)


def handle_telegram_update(
    update: dict[str, Any],
    cfg: dict[str, Any] | None = None,
    client: httpx.Client | None = None,
    send_reply: bool = True,
    model_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Process one Telegram Update object with role checks, inline callbacks, and shared orchestrator."""
    if _mark_update_seen(update.get("update_id")):
        return {"handled": False, "reason": "duplicate_update"}

    cb = update.get("callback_query")
    if cb:
        return _handle_callback_query(cb, client=client, send_reply=send_reply)

    msg = update.get("message") or update.get("edited_message") or {}
    chat = msg.get("chat") or {}
    text = str(msg.get("text") or "").strip()
    if not chat or "id" not in chat or not text:
        return {"handled": False, "reason": "no_text_message"}

    chat_id = str(chat["id"])
    tokens = text.split()
    cmd = tokens[0].split("@")[0].lower()
    is_admin = is_chat_admin(chat_id, client=client)

    if cmd == "/myid":
        reply = f"ID Telegram kamu: {chat_id}"
        authorized = is_chat_authorized(chat_id, client=client)
        if not authorized:
            reply += "\n(Status: belum terdaftar. Berikan ID ini ke pemilik/admin Sun Mart.)"
        if send_reply:
            send_telegram_message(chat_id, reply, client=client)
        return {"handled": True, "authorized": authorized, "chat_id": chat_id, "reply": reply}

    if not is_chat_authorized(chat_id, client=client):
        reply = (
            f"Maaf, akses ditolak. chat_id {chat_id} belum terdaftar untuk mengakses data Sun Mart. "
            "Hubungi pemilik/admin untuk mendaftarkan ID kamu."
        )
        if send_reply:
            send_telegram_message(chat_id, reply, client=client)
        return {"handled": True, "authorized": False, "chat_id": chat_id, "reply": reply}

    if cmd == "/start":
        admin_hint = "\nAdmin: ketik /sync_forecast atau /schedule (detail lengkap ada di /help)." if is_admin else ""
        reply = (
            "Halo! Saya asisten AI Sun Mart.\n"
            "Tanyakan stok produk, perkiraan permintaan 7 hari, prioritas restock, atau arti status/flags.\n"
            f"Perintah: /help untuk panduan & contoh, /reset untuk obrolan baru, /myid untuk cek ID.{admin_hint}"
        )
        if send_reply:
            send_telegram_message(chat_id, reply, client=client)
        return {"handled": True, "authorized": True, "is_admin": is_admin, "chat_id": chat_id, "reply": reply}

    if cmd == "/help":
        reply = truncate_telegram_text(build_telegram_help_text(is_admin=is_admin))
        if send_reply:
            send_telegram_message(chat_id, reply, client=client)
        return {"handled": True, "authorized": True, "is_admin": is_admin, "chat_id": chat_id, "reply": reply}

    if cmd == "/reset":
        try:
            clear_chat_history("telegram", chat_id, strict=False, client=client)
        except RuntimeError:
            pass
        reply = "Riwayat obrolan direset. Silakan ajukan pertanyaan baru seputar Sun Mart."
        if send_reply:
            send_telegram_message(chat_id, reply, client=client)
        return {"handled": True, "authorized": True, "is_admin": is_admin, "chat_id": chat_id, "reply": reply}

    if cmd == "/export":
        status_filter = "semua"
        target_origin: date | None = None
        for arg in tokens[1:]:
            low = arg.strip().lower()
            if low in {"semua", "prioritas"}:
                status_filter = low
                continue
            try:
                target_origin = date.fromisoformat(arg.strip())
            except ValueError:
                err_txt = "Format /export tidak valid. Contoh: /export | /export prioritas | /export 2026-12-17"
                if send_reply:
                    send_telegram_message(chat_id, err_txt, client=client)
                return {"handled": True, "authorized": True, "is_admin": is_admin, "chat_id": chat_id, "reply": err_txt}

        try:
            out = generate_restock_export(origin_date=target_origin, status_filter=status_filter, cfg=cfg, client=client)
            caption = format_export_caption(out)
            if send_reply:
                send_telegram_document(chat_id, out["filename"], out["content"], caption=caption, client=client)
            reply = caption
        except (ValueError, RuntimeError, httpx.HTTPError) as exc:
            reply = f"Gagal membuat/mengirim file Excel: {exc}"
            if send_reply:
                send_telegram_message(chat_id, reply, client=client)
        return {"handled": True, "authorized": True, "is_admin": is_admin, "chat_id": chat_id, "reply": reply}

    if cmd in {"/sync_forecast", "/schedule", "/adduser", "/listusers", "/deluser"}:
        reply_markup: dict[str, Any] | None = None
        if not is_admin:
            reply = "Maaf, perintah ini khusus admin Sun Mart terdaftar."
        elif cmd == "/sync_forecast":
            reply = truncate_telegram_text(
                _handle_sync_command(
                    tokens,
                    cfg=cfg,
                    model_bundle=model_bundle,
                    client=client,
                    chat_id=chat_id,
                    run_async=send_reply,
                )
            )
        elif cmd == "/schedule":
            reply = truncate_telegram_text(_handle_schedule_command(tokens))
        elif cmd == "/adduser":
            raw_reply, reply_markup = _handle_adduser_command(tokens, actor_chat_id=chat_id, client=client)
            reply = truncate_telegram_text(raw_reply)
        elif cmd == "/listusers":
            reply = truncate_telegram_text(_handle_listusers_command(client=client))
        else:
            reply = truncate_telegram_text(_handle_deluser_command(tokens, actor_chat_id=chat_id, client=client))
        if send_reply:
            send_telegram_message(chat_id, reply, client=client, reply_markup=reply_markup)
        return {"handled": True, "authorized": True, "is_admin": is_admin, "chat_id": chat_id, "reply": reply}

    try:
        history = fetch_chat_history("telegram", chat_id, limit=8, strict=False, client=client)
    except RuntimeError:
        history = []

    agent_res = ask_agent(
        text,
        history=history,
        cfg=cfg,
        client=client,
        is_admin=is_admin,
        model_bundle=model_bundle,
        actor_id=chat_id,
        channel="telegram",
    )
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
        "is_admin": is_admin,
        "chat_id": chat_id,
        "reply": reply,
        "tools_used": agent_res["tools_used"],
        "fallback_used": agent_res["fallback_used"],
    }


def run_polling() -> None:
    """Simple long-polling runner for local testing without a public HTTPS webhook URL."""
    load_dotenv(REPO_ROOT / ".env")
    token = telegram_bot_token()
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN belum diisi di .env")

    cfg = load_yaml_config()
    offset = 0
    print("Telegram bot polling aktif (Ctrl+C untuk berhenti)...")
    with httpx.Client(timeout=35.0) as http:
        try:
            sync_telegram_commands(client=http)
        except httpx.HTTPError:
            pass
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
