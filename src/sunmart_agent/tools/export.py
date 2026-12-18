"""Agent tool for generating and sending 2-sheet Excel restock + forecast reports."""
from __future__ import annotations

from typing import Any

import httpx

from sunmart_agent.tools.common import parse_optional_date
from sunmart_api.config import telegram_bot_token
from sunmart_api.services.excel_export import generate_restock_export

EXPORT_DECLARATION: dict[str, Any] = {
    "name": "export_restock_excel",
    "description": (
        "Buat laporan file Excel (.xlsx) 2 sheet berisi seluruh daftar Restock Prioritas dan Forecast 7 Hari. "
        "Jika dipanggil dari Telegram, file otomatis dikirim ke chat; jika dari Web, mengembalikan ringkasan & endpoint unduhan."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "origin_date": {"type": "STRING", "description": "Tanggal snapshot forecast YYYY-MM-DD (opsional, default terbaru)."},
            "status_filter": {
                "type": "STRING",
                "enum": ["semua", "prioritas", "Kritis", "Segera restock", "Cek manual", "Aman"],
                "description": "Filter status pada sheet Restock Prioritas (default: semua).",
            },
        },
    },
}


def format_export_caption(summary: dict[str, Any]) -> str:
    """Build concise plain-text caption summarizing exported Excel sheets."""
    c = summary["counts"]
    return (
        f"Laporan Excel Sun Mart (origin: {summary['origin_date']})\n"
        f"- Sheet 1 (Restock Prioritas): {summary['restock_rows']} SKU "
        f"[Kritis: {c['kritis']}, Segera restock: {c['segera_restock']}, Cek manual: {c['cek_manual']}, Aman: {c['aman']}]\n"
        f"- Sheet 2 (Forecast 7 Hari): {summary['forecast_rows']} SKU lengkap"
    )


def export_restock_excel(
    origin_date: str | None = None,
    status_filter: str = "semua",
    channel: str = "web",
    actor_id: str | None = None,
    cfg: dict[str, Any] | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Generate 2-sheet Excel report; send via Telegram `sendDocument` when channel='telegram'."""
    try:
        parsed_origin = parse_optional_date(origin_date)
    except ValueError:
        return {"error": "Format origin_date harus YYYY-MM-DD."}

    try:
        out = generate_restock_export(
            origin_date=parsed_origin,
            status_filter=status_filter or "semua",
            cfg=cfg,
            client=client,
        )
    except (ValueError, RuntimeError) as exc:
        return {"error": str(exc)}

    sent_tg = False
    if channel == "telegram" and actor_id and telegram_bot_token():
        from sunmart_channels.telegram.bot import send_telegram_document

        try:
            sent_tg = send_telegram_document(
                chat_id=actor_id,
                filename=out["filename"],
                file_bytes=out["content"],
                caption=format_export_caption(out),
                client=client,
            )
        except httpx.HTTPError:
            return {"error": "File Excel siap, tetapi gagal mengirim dokumen ke Telegram."}

    res: dict[str, Any] = {
        "sent_to_telegram": sent_tg,
        "filename": out["filename"],
        "origin_date": out["origin_date"],
        "is_mock": out["is_mock_forecast"] or out["is_mock_stock"],
        "counts": out["counts"],
        "restock_rows": out["restock_rows"],
        "forecast_rows": out["forecast_rows"],
    }
    if not sent_tg:
        res["download_endpoint"] = "/restock/export"
        res["status_filter"] = status_filter or "semua"
    return res
