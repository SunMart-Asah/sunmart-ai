"""Lightweight persistent asyncio scheduler (WIB / Asia/Jakarta) for auto-forecast."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from copy import deepcopy
from datetime import datetime, timedelta
import json
import logging
import threading
from typing import Any

import httpx

from sunmart_api.config import forecast_schedule_path, forecast_sync_enabled
from sunmart_api.services.forecast_sync import (
    WIB_TZ,
    format_sync_summary_text,
    now_wib,
    sync_and_run_forecast,
    trigger_sunmart_restock_sync,
)

SCHEDULE_GRACE_MINUTES = 15
logger = logging.getLogger(__name__)

DAY_INDEX: dict[str, int] = {
    "mon": 0,
    "tue": 1,
    "wed": 2,
    "thu": 3,
    "fri": 4,
    "sat": 5,
    "sun": 6,
}

DAY_ALIASES: dict[str, str] = {
    "mon": "mon",
    "monday": "mon",
    "senin": "mon",
    "sen": "mon",
    "tue": "tue",
    "tuesday": "tue",
    "selasa": "tue",
    "sel": "tue",
    "wed": "wed",
    "wednesday": "wed",
    "rabu": "wed",
    "rab": "wed",
    "thu": "thu",
    "thursday": "thu",
    "kamis": "thu",
    "kam": "thu",
    "fri": "fri",
    "friday": "fri",
    "jumat": "fri",
    "jum'at": "fri",
    "jum": "fri",
    "sat": "sat",
    "saturday": "sat",
    "sabtu": "sat",
    "sab": "sat",
    "sun": "sun",
    "sunday": "sun",
    "minggu": "sun",
    "ahad": "sun",
    "min": "sun",
}

DAY_LABELS_ID: dict[str, str] = {
    "mon": "Senin",
    "tue": "Selasa",
    "wed": "Rabu",
    "thu": "Kamis",
    "fri": "Jumat",
    "sat": "Sabtu",
    "sun": "Minggu",
}

DEFAULT_SCHEDULE: dict[str, Any] = {
    "enabled": True,
    "frequency": "weekly",
    "day_of_week": "mon",
    "hour": 6,
    "minute": 0,
    "last_run_date_wib": None,
    "last_run_at": None,
    "last_status": None,
    "last_origin_date": None,
    "last_error": None,
    "updated_at": None,
}

_STATE_LOCK = threading.Lock()


def normalize_day_of_week(raw: str) -> str:
    """Normalize English/Indonesian day names into canonical 3-letter code (`mon`..`sun`)."""
    cleaned = str(raw or "").strip().lower()
    if cleaned not in DAY_ALIASES:
        raise ValueError(
            "Hari tidak dikenali. Gunakan Senin..Minggu atau mon..sun (mis. senin, rabu, mon, wed)."
        )
    return DAY_ALIASES[cleaned]


def _validate_state(raw: dict[str, Any]) -> dict[str, Any]:
    state = deepcopy(DEFAULT_SCHEDULE)
    state.update({k: raw[k] for k in DEFAULT_SCHEDULE if k in raw})

    state["enabled"] = bool(state["enabled"])
    freq = str(state["frequency"]).strip().lower()
    if freq not in {"weekly", "daily"}:
        raise ValueError("frequency harus 'weekly' atau 'daily'.")
    state["frequency"] = freq
    state["day_of_week"] = normalize_day_of_week(str(state.get("day_of_week") or "mon"))

    hour = int(state["hour"])
    minute = int(state["minute"])
    if not (0 <= hour <= 23):
        raise ValueError("hour harus antara 0 sampai 23 WIB.")
    if not (0 <= minute <= 59):
        raise ValueError("minute harus antara 0 sampai 59.")
    state["hour"] = hour
    state["minute"] = minute
    return state


def _load_unlocked() -> dict[str, Any]:
    path = forecast_schedule_path()
    if not path.exists():
        return deepcopy(DEFAULT_SCHEDULE)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return deepcopy(DEFAULT_SCHEDULE)
        return _validate_state(data)
    except Exception:
        return deepcopy(DEFAULT_SCHEDULE)


def _save_unlocked(state: dict[str, Any]) -> None:
    path = forecast_schedule_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def load_schedule() -> dict[str, Any]:
    """Read persisted scheduler configuration JSON (or defaults if absent)."""
    with _STATE_LOCK:
        return _load_unlocked()


def compute_next_run_wib(state: dict[str, Any], now: datetime | None = None) -> str | None:
    """Compute next upcoming WIB ISO timestamp for an active schedule."""
    if not state.get("enabled"):
        return None
    ref = (now or now_wib()).astimezone(WIB_TZ)
    ref_minute = ref.replace(second=0, microsecond=0)
    hour = int(state["hour"])
    minute = int(state["minute"])
    freq = state["frequency"]
    target_weekday = DAY_INDEX[state["day_of_week"]]

    for offset in range(8):
        cand_date = (ref + timedelta(days=offset)).date()
        if state.get("last_run_date_wib") == cand_date.isoformat():
            continue
        if freq == "weekly" and cand_date.weekday() != target_weekday:
            continue
        cand_dt = datetime(cand_date.year, cand_date.month, cand_date.day, hour, minute, tzinfo=WIB_TZ)
        if cand_dt >= ref_minute:
            return cand_dt.isoformat()
    return None


def get_schedule_status(now: datetime | None = None) -> dict[str, Any]:
    """Return full scheduler status including env toggle and next scheduled WIB run."""
    state = load_schedule()
    return {
        **state,
        "timezone": "Asia/Jakarta",
        "scheduler_enabled_env": forecast_sync_enabled(),
        "next_run_wib": compute_next_run_wib(state, now=now),
    }


def update_schedule(
    enabled: bool | None = None,
    frequency: str | None = None,
    day_of_week: str | None = None,
    hour: int | None = None,
    minute: int | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Persist updated schedule settings atomically and apply immediately without server restart."""
    ref = (now or now_wib()).astimezone(WIB_TZ)
    with _STATE_LOCK:
        state = _load_unlocked()
        if enabled is not None:
            state["enabled"] = bool(enabled)
        if frequency is not None:
            state["frequency"] = str(frequency).strip().lower()
        if day_of_week is not None:
            state["day_of_week"] = normalize_day_of_week(day_of_week)
        if hour is not None:
            state["hour"] = int(hour)
        if minute is not None:
            state["minute"] = int(minute)

        validated = _validate_state(state)
        validated["updated_at"] = ref.isoformat()

        # Allow same-day rescheduling to trigger later today when testing or shifting time forward
        today_str = ref.date().isoformat()
        new_sched_mins = validated["hour"] * 60 + validated["minute"]
        now_mins = ref.hour * 60 + ref.minute
        if validated.get("last_run_date_wib") == today_str and new_sched_mins > now_mins:
            validated["last_run_date_wib"] = None

        _save_unlocked(validated)

    return {
        **validated,
        "timezone": "Asia/Jakarta",
        "scheduler_enabled_env": forecast_sync_enabled(),
        "next_run_wib": compute_next_run_wib(validated, now=ref),
    }


def is_schedule_due(state: dict[str, Any], now: datetime | None = None) -> bool:
    """Return True once per scheduled day within the configured WIB grace window."""
    if not state.get("enabled"):
        return False
    ref = (now or now_wib()).astimezone(WIB_TZ)
    if state.get("last_run_date_wib") == ref.date().isoformat():
        return False
    if state.get("frequency") == "weekly":
        if ref.weekday() != DAY_INDEX.get(str(state.get("day_of_week", "mon")), 0):
            return False

    now_mins = ref.hour * 60 + ref.minute
    sched_mins = int(state["hour"]) * 60 + int(state["minute"])
    return 0 <= (now_mins - sched_mins) <= SCHEDULE_GRACE_MINUTES


def format_schedule_text(status: dict[str, Any]) -> str:
    """Format scheduler status into concise plain Indonesian text for Telegram admins."""
    active_txt = "Aktif" if status["enabled"] else "Nonaktif"
    env_txt = "" if status.get("scheduler_enabled_env", True) else " (loop background server dimatikan via env)"
    day_id = DAY_LABELS_ID.get(status["day_of_week"], status["day_of_week"])
    hhmm = f"{int(status['hour']):02d}:{int(status['minute']):02d}"
    pola = f"Mingguan setiap {day_id} pukul {hhmm} WIB" if status["frequency"] == "weekly" else f"Harian setiap pukul {hhmm} WIB"

    lines = [
        f"Jadwal Auto-Forecast: {active_txt}{env_txt}",
        f"- Pola: {pola}",
        f"- Jadwal berikutnya: {status.get('next_run_wib') or '-'}",
    ]
    if status.get("last_run_at"):
        lines.append(
            f"- Eksekusi terakhir: {status['last_run_at']} "
            f"(status: {status.get('last_status') or '-'}, origin: {status.get('last_origin_date') or '-'})"
        )
    if status.get("last_error"):
        lines.append(f"- Catatan error terakhir: {status['last_error']}")

    lines.append("")
    lines.append("Contoh ubah cepat: /schedule weekly mon 06:00 | /schedule daily 05:30 | /schedule off | /schedule on")
    return "\n".join(lines)


def _default_notify_admins(message: str, client: httpx.Client | None = None) -> None:
    from sunmart_channels.telegram.bot import notify_telegram_admins

    notify_telegram_admins(message, client=client)


def run_scheduled_tick(
    cfg: dict[str, Any] | None = None,
    model_bundle: dict[str, Any] | None = None,
    now: datetime | None = None,
    client: httpx.Client | None = None,
    notifier: Callable[[str], Any] | None = None,
) -> bool:
    """Evaluate scheduler once; run forecast sync if due, record outcome, and notify Telegram admins."""
    ref = (now or now_wib()).astimezone(WIB_TZ)
    today_str = ref.date().isoformat()

    with _STATE_LOCK:
        state = _load_unlocked()
        if not is_schedule_due(state, now=ref):
            return False
        state["last_run_date_wib"] = today_str
        state["last_run_at"] = ref.isoformat()
        state["last_status"] = "running"
        state["last_error"] = None
        _save_unlocked(state)

    notify = notifier or (lambda text: _default_notify_admins(text, client=client))
    try:
        summary = sync_and_run_forecast(cfg=cfg, model_bundle=model_bundle, client=client)
    except Exception as exc:
        err_msg = str(exc)
        with _STATE_LOCK:
            cur = _load_unlocked()
            cur["last_status"] = "error"
            cur["last_error"] = err_msg
            cur["last_run_at"] = now_wib().isoformat()
            _save_unlocked(cur)
        try:
            notify(f"Peringatan: Auto-forecast terjadwal gagal dijalankan ({err_msg}).")
        except Exception:
            pass
        return True

    with _STATE_LOCK:
        cur = _load_unlocked()
        cur["last_status"] = "success"
        cur["last_origin_date"] = summary["origin_date"]
        cur["last_error"] = None
        cur["last_run_at"] = now_wib().isoformat()
        _save_unlocked(cur)

    # Run after forecast persistence and lock release so backend callbacks (`GET /forecast`, `POST /restock`) cannot deadlock.
    try:
        trigger_sunmart_restock_sync(origin_date=summary.get("origin_date"), client=client)
    except Exception as exc:
        logger.error("Error tak terduga saat memicu sinkronisasi restock SunMart: %s", exc)

    try:
        notify(format_sync_summary_text(summary, trigger_label="Terjadwal Otomatis"))
    except Exception:
        pass
    return True


async def scheduler_loop(app_state: Any, check_interval_seconds: float = 30.0) -> None:
    """Background asyncio loop polling schedule JSON until server shutdown."""
    while True:
        try:
            if forecast_sync_enabled():
                await asyncio.to_thread(
                    run_scheduled_tick,
                    getattr(app_state, "cfg", None),
                    getattr(app_state, "model_bundle", None),
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            pass
        await asyncio.sleep(check_interval_seconds)
