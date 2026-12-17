"""Demand forecast query tool and shared Supabase candidate loader."""
from __future__ import annotations

from datetime import date
from typing import Any

import httpx

from sunmart_agent.tools.common import clamp_limit, parse_optional_date
from sunmart_agent.tools.mock_inventory import MOCK_FORECAST_DEFAULTS, default_mock_origin
from sunmart_api.services.forecast_store import fetch_forecasts
from sunmart_api.services.forecast_sync import sync_and_run_forecast
from sunmart_api.services.supabase_client import SupabaseConfigError

FORECAST_DECLARATION: dict[str, Any] = {
    "name": "get_demand_forecast",
    "description": (
        "Baca hasil perkiraan permintaan 7 hari ke depan tersimpan dari Supabase "
        "(selaras filter GET /forecast). Gunakan sort_by='terjarang' untuk barang yang paling jarang dibeli."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "query": {"type": "STRING", "description": "Cari nama produk atau sku_id."},
            "sku_id": {"type": "STRING", "description": "Filter tepat satu sku_id."},
            "tier": {"type": "STRING", "enum": ["A", "B", "C"], "description": "Filter tier produk (opsional; kosongkan untuk semua tier)."},
            "status": {
                "type": "STRING",
                "enum": ["ok", "tidak_menentu", "riwayat_kurang", "tidak_laku_30_hari"],
                "description": "Filter status forecast.",
            },
            "origin_date": {"type": "STRING", "description": "Tanggal snapshot YYYY-MM-DD (opsional)."},
            "sort_by": {
                "type": "STRING",
                "enum": ["terlaris", "terjarang"],
                "description": "Urutan hasil: terlaris (default) atau terjarang (sold_days_56 & qty_56 terkecil).",
            },
            "offset": {"type": "INTEGER", "description": "Mulai indeks ke-N untuk halaman berikutnya (>= 0)."},
            "limit": {"type": "INTEGER", "description": "Maksimal item (1-20)."},
        },
    },
}


def _forecast_sort_key(row: dict[str, Any], sort_by: str) -> tuple[Any, ...]:
    if sort_by == "terjarang":
        tier_rank = {"C": 0, "B": 1, "A": 2}
        return (
            tier_rank.get(str(row.get("tier", "C")), 9),
            int(row.get("sold_days_56") or 0),
            float(row.get("qty_56") or 0.0),
            float(row["forecast_7d"]) if row.get("forecast_7d") is not None else -1.0,
            str(row.get("sku_id", "")),
        )
    tier_rank = {"A": 0, "B": 1, "C": 2}
    fc = float(row["forecast_7d"]) if row.get("forecast_7d") is not None else -1.0
    return (tier_rank.get(str(row.get("tier", "C")), 9), -fc, str(row.get("sku_id", "")))


def get_demand_forecast(
    query: str | None = None,
    sku_id: str | None = None,
    tier: str | None = None,
    status: str | None = None,
    origin_date: str | None = None,
    sort_by: str = "terlaris",
    offset: int = 0,
    limit: int = 15,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Read compact Top-N forecast rows from Supabase (falls back to mock if unconfigured)."""
    safe_limit = clamp_limit(limit)
    safe_offset = max(0, int(offset or 0))
    safe_sort = "terjarang" if sort_by == "terjarang" else "terlaris"
    try:
        parsed_origin = parse_optional_date(origin_date)
    except ValueError:
        return {"is_mock": False, "error": "Format origin_date harus YYYY-MM-DD.", "items": []}

    try:
        data = fetch_forecasts(
            origin_date=parsed_origin,
            sku_id=sku_id,
            q=query,
            tier=tier,
            status=status,
            sort_by=safe_sort,
            limit=safe_limit,
            offset=safe_offset,
            client=client,
        )
        return {
            "is_mock": False,
            "origin_date": str(data["origin_date"]) if data.get("origin_date") else None,
            "model_version": data.get("model_version"),
            "total_matching": int(data.get("total", 0)),
            "items": [
                {
                    "sku_id": it["sku_id"],
                    "item_name": it.get("item_name"),
                    "category": it.get("category"),
                    "tier": it["tier"],
                    "demand_class": it["demand_class"],
                    "status": it["status"],
                    "forecast_7d": it["forecast_7d"],
                    "sold_days_56": it.get("sold_days_56"),
                    "qty_56": it.get("qty_56"),
                    "max_weekly_qty_8w": it.get("max_weekly_qty_8w"),
                    "last_sale_date": it.get("last_sale_date"),
                }
                for it in data.get("items", [])[:safe_limit]
            ],
        }
    except SupabaseConfigError:
        rows = list(MOCK_FORECAST_DEFAULTS)
        if sku_id:
            rows = [r for r in rows if r["sku_id"] == sku_id]
        if tier:
            rows = [r for r in rows if r["tier"] == tier]
        if status:
            rows = [r for r in rows if r["status"] == status]
        if query and query.strip():
            needle = query.strip().lower()
            rows = [r for r in rows if needle in r["sku_id"].lower() or needle in (r.get("item_name") or "").lower()]
        rows.sort(key=lambda r: _forecast_sort_key(r, safe_sort))
        return {
            "is_mock": True,
            "note": "Memakai data forecast simulasi sementara.",
            "origin_date": str(default_mock_origin()),
            "total_matching": len(rows),
            "items": rows[safe_offset : safe_offset + safe_limit],
        }
    except RuntimeError:
        return {"is_mock": False, "error": "Gagal membaca data perkiraan permintaan saat ini.", "items": []}


def load_forecast_candidates(
    query: str | None,
    origin_date: date | None,
    client: httpx.Client | None,
) -> tuple[list[dict[str, Any]], date, bool]:
    """Fetch forecast candidates from Supabase (Tier A+B when unfiltered) or mock defaults."""
    try:
        if query and query.strip():
            res = fetch_forecasts(origin_date=origin_date, q=query.strip(), limit=100, offset=0, client=client)
            rows = res.get("items", [])
            origin = date.fromisoformat(str(res["origin_date"])) if res.get("origin_date") else (origin_date or default_mock_origin())
            return rows, origin, False

        combined: list[dict[str, Any]] = []
        origin_val: date | None = origin_date
        for t in ("A", "B"):
            for offset in (0, 1000):
                res = fetch_forecasts(origin_date=origin_date, tier=t, limit=1000, offset=offset, client=client)
                if origin_val is None and res.get("origin_date"):
                    origin_val = date.fromisoformat(str(res["origin_date"]))
                batch = res.get("items", [])
                combined.extend(batch)
                if len(batch) < 1000:
                    break
        if combined:
            return combined, origin_val or default_mock_origin(), False
        return list(MOCK_FORECAST_DEFAULTS), default_mock_origin(), True
    except SupabaseConfigError:
        return list(MOCK_FORECAST_DEFAULTS), default_mock_origin(), True


FORECAST_SYNC_DECLARATION: dict[str, Any] = {
    "name": "trigger_forecast_sync",
    "description": (
        "Khusus admin: tarik penjualan 56 hari terbaru dan master produk dari backend toko, "
        "hitung ulang perkiraan permintaan 7 hari ke depan, simpan ke Supabase, dan tampilkan ringkasannya."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "as_of_date": {
                "type": "STRING",
                "description": "Opsional tanggal tutup penjualan YYYY-MM-DD (kosongkan untuk memakai kemarin WIB).",
            },
        },
    },
}


def trigger_forecast_sync(
    as_of_date: str | None = None,
    cfg: dict[str, Any] | None = None,
    model_bundle: dict[str, Any] | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Admin tool: run `/ml/products` + `/ml/sales` forecast sync pipeline and return compact summary."""
    try:
        parsed = parse_optional_date(as_of_date)
    except ValueError:
        return {"error": "Format as_of_date harus YYYY-MM-DD."}

    try:
        return sync_and_run_forecast(
            as_of_date=parsed,
            cfg=cfg,
            model_bundle=model_bundle,
            client=client,
        )
    except (ValueError, RuntimeError) as exc:
        return {"error": str(exc)}
