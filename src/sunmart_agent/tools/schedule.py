"""Admin tool for inspecting and dynamically updating the forecast scheduler."""
from __future__ import annotations

from typing import Any

from sunmart_api.services.scheduler import get_schedule_status, update_schedule

SCHEDULE_DECLARATION: dict[str, Any] = {
    "name": "manage_forecast_schedule",
    "description": (
        "Khusus admin: lihat atau ubah jadwal otomatis perhitungan forecast (zona waktu WIB / Asia/Jakarta) "
        "tanpa restart server. Default mingguan setiap Senin pukul 06:00 WIB."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "action": {
                "type": "STRING",
                "enum": ["get", "update"],
                "description": "'get' untuk melihat jadwal saat ini, 'update' untuk mengubah jadwal.",
            },
            "enabled": {"type": "BOOLEAN", "description": "Aktifkan (true) atau matikan (false) jadwal otomatis."},
            "frequency": {
                "type": "STRING",
                "enum": ["weekly", "daily"],
                "description": "Frekuensi jadwal: mingguan ('weekly') atau harian ('daily').",
            },
            "day_of_week": {
                "type": "STRING",
                "description": "Hari untuk jadwal mingguan: senin..minggu atau mon..sun.",
            },
            "hour": {"type": "INTEGER", "description": "Jam eksekusi dalam WIB (0-23)."},
            "minute": {"type": "INTEGER", "description": "Menit eksekusi dalam WIB (0-59)."},
        },
    },
}


def manage_forecast_schedule(
    action: str = "get",
    enabled: bool | None = None,
    frequency: str | None = None,
    day_of_week: str | None = None,
    hour: int | None = None,
    minute: int | None = None,
) -> dict[str, Any]:
    """Read or update dynamic forecast schedule configuration."""
    act = (action or "get").strip().lower()
    if act == "get":
        return get_schedule_status()
    if act != "update":
        return {"error": "action harus 'get' atau 'update'."}

    if all(v is None for v in (enabled, frequency, day_of_week, hour, minute)):
        return {"error": "Sertakan minimal satu perubahan jadwal (enabled, frequency, day_of_week, hour, atau minute)."}

    try:
        return update_schedule(
            enabled=enabled,
            frequency=frequency,
            day_of_week=day_of_week,
            hour=hour,
            minute=minute,
        )
    except ValueError as exc:
        return {"error": str(exc)}
