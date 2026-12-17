"""Restock recommendation tool combining forecast snapshots with current stock."""
from __future__ import annotations

from typing import Any

import httpx
from pydantic import ValidationError

from sunmart_agent.tools.common import (
    STATUS_PRIORITY,
    backend_settings,
    clamp_limit,
    fetch_backend_stock_page,
    parse_optional_date,
)
from sunmart_agent.tools.forecast import load_forecast_candidates
from sunmart_agent.tools.mock_inventory import synthetic_stock_for_sku
from sunmart_api.schemas.restock import RestockParams
from sunmart_api.services.forecast import load_config
from sunmart_api.services.restock import run_restock

RESTOCK_DECLARATION: dict[str, Any] = {
    "name": "get_restock_recommendation",
    "description": (
        "Hitung prioritas restock (Kritis, Segera restock, Aman, Cek manual), ringkasan total, "
        "target_stock, safety_stock, reorder_point, sisa hari stok, saran beli (suggested_order), "
        "serta konteks tier, demand_class, qty_56, max_weekly_qty_8w, dan flags/risiko data. "
        "Parameter simulasi bersifat opsional (default mengikuti pengaturan toko)."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "query": {"type": "STRING", "description": "Cari nama produk atau sku_id tertentu (opsional)."},
            "status_filter": {
                "type": "STRING",
                "enum": ["prioritas", "Kritis", "Segera restock", "Cek manual", "Aman", "semua"],
                "description": "prioritas = Kritis + Segera restock + Cek manual.",
            },
            "only_unreliable": {
                "type": "BOOLEAN",
                "description": "True untuk hanya menampilkan stok minus / perlu stock opname.",
            },
            "origin_date": {"type": "STRING", "description": "Tanggal snapshot YYYY-MM-DD (opsional)."},
            "safety_mode": {
                "type": "STRING",
                "enum": ["service_level", "percent"],
                "description": "Opsional simulasi mode stok pengaman (biarkan kosong untuk default toko).",
            },
            "service_level": {"type": "NUMBER", "description": "Opsional simulasi tingkat layanan: 0.8, 0.9, atau 0.95."},
            "safety_percent": {"type": "NUMBER", "description": "Opsional persentase pengaman untuk mode percent (mis. 0.2)."},
            "lead_time_days": {"type": "INTEGER", "description": "Opsional simulasi lama pengiriman pemasok dalam hari (>= 0)."},
            "review_period_days": {"type": "INTEGER", "description": "Opsional simulasi jarak cek/pesan ulang dalam hari (>= 1)."},
            "limit": {"type": "INTEGER", "description": "Maksimal item teratas (1-20)."},
        },
    },
}


def _load_backend_stock_map(
    base_url: str,
    token: str,
    query: str | None,
    client: httpx.Client | None,
) -> dict[str, dict[str, Any]]:
    stock_map: dict[str, dict[str, Any]] = {}
    for page in range(1, 21):
        data = fetch_backend_stock_page(
            base_url=base_url,
            token=token,
            query=query,
            page=page,
            size=500,
            client=client,
        )
        items = data.get("items", [])
        for it in items:
            sku = str(it.get("sku") or it.get("sku_id", "")).strip()
            if sku:
                stock_map[sku] = it
        if len(items) < 500 or page * 500 >= int(data.get("total", 0)):
            break
    return stock_map


def get_restock_recommendation(
    query: str | None = None,
    status_filter: str = "prioritas",
    only_unreliable: bool = False,
    origin_date: str | None = None,
    safety_mode: str | None = None,
    service_level: float | None = None,
    safety_percent: float | None = None,
    lead_time_days: int | None = None,
    review_period_days: int | None = None,
    limit: int = 15,
    cfg: dict[str, Any] | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Combine forecast snapshot + stock, compute restock in Python, return summary counts + Top-N."""
    safe_limit = clamp_limit(limit)
    active_cfg = cfg or load_config()
    try:
        parsed_origin = parse_optional_date(origin_date)
    except ValueError:
        return {"error": "Format origin_date harus YYYY-MM-DD.", "items": []}

    raw_overrides = {
        "safety_mode": safety_mode,
        "service_level": service_level,
        "safety_percent": safety_percent,
        "lead_time_days": lead_time_days,
        "review_period_days": review_period_days,
    }
    non_null = {k: v for k, v in raw_overrides.items() if v is not None}
    try:
        req_params = RestockParams(**non_null).model_dump(exclude_none=True) if non_null else None
    except ValidationError:
        return {"error": "Parameter simulasi restock tidak valid.", "items": []}

    try:
        candidates, snap_origin, is_mock_forecast = load_forecast_candidates(query, parsed_origin, client)
    except RuntimeError:
        return {"error": "Gagal memuat data perkiraan permintaan saat ini.", "items": []}

    if query and query.strip() and is_mock_forecast:
        needle = query.strip().lower()
        candidates = [
            c for c in candidates if needle in c["sku_id"].lower() or needle in (c.get("item_name") or "").lower()
        ]

    if not candidates:
        return {
            "origin_date": str(snap_origin),
            "counts": {"total_evaluated": 0, "kritis": 0, "segera_restock": 0, "cek_manual": 0, "aman": 0, "perlu_opname": 0},
            "items": [],
        }

    base_url, token = backend_settings()
    is_mock_stock = not bool(base_url)
    stock_map: dict[str, dict[str, Any]] = {}
    if base_url:
        try:
            stock_map = _load_backend_stock_map(base_url, token, query, client)
        except httpx.HTTPError:
            return {"error": "Gagal mengambil data stok terkini dari layanan inventaris.", "items": []}

    candidate_by_sku = {str(c["sku_id"]): c for c in candidates}
    restock_inputs = []
    for idx, c in enumerate(candidates):
        sku = str(c["sku_id"])
        if is_mock_stock:
            cur_stock, reliability = synthetic_stock_for_sku(sku, c.get("forecast_7d"), idx)
        else:
            st = stock_map.get(sku)
            if st is not None:
                cur_stock = float(st.get("current_stock", 0.0))
                reliability = "Perlu diverifikasi" if cur_stock < 0 else "Terverifikasi"
            else:
                cur_stock = 0.0
                reliability = "Belum pernah dicek"

        restock_inputs.append({
            "sku_id": sku,
            "item_name": c.get("item_name"),
            "category": c.get("category"),
            "tier": c["tier"],
            "demand_class": c.get("demand_class"),
            "forecast_7d": c.get("forecast_7d"),
            "qty_56": c.get("qty_56"),
            "max_weekly_qty_8w": c.get("max_weekly_qty_8w"),
            "status": c.get("status"),
            "current_stock": cur_stock,
            "stock_reliability": reliability,
        })

    try:
        result = run_restock(items=restock_inputs, origin_date=snap_origin, cfg=active_cfg, req_params=req_params)
    except ValueError as exc:
        return {"error": str(exc), "items": []}
    all_items = result["items"]
    counts = {
        "total_evaluated": len(all_items),
        "kritis": sum(1 for i in all_items if i["status"] == "Kritis"),
        "segera_restock": sum(1 for i in all_items if i["status"] == "Segera restock"),
        "cek_manual": sum(1 for i in all_items if i["status"] == "Cek manual"),
        "aman": sum(1 for i in all_items if i["status"] == "Aman"),
        "perlu_opname": sum(1 for i in all_items if "stock_unreliable" in i["flags"]),
    }

    filt = all_items
    if only_unreliable:
        filt = [i for i in filt if "stock_unreliable" in i["flags"]]
    sf = (status_filter or "prioritas").strip().lower()
    if sf == "prioritas":
        filt = [i for i in filt if i["status"] in {"Kritis", "Segera restock", "Cek manual"}]
    elif sf != "semua":
        filt = [i for i in filt if i["status"].lower() == sf]

    filt.sort(
        key=lambda i: (
            STATUS_PRIORITY.get(i["status"], 9),
            i["days_left"] if i["days_left"] is not None else 9999.0,
            -int(i["suggested_order"]),
        )
    )
    compact_items = []
    for i in filt[:safe_limit]:
        src = candidate_by_sku.get(str(i["sku_id"]), {})
        compact_items.append({
            "sku_id": i["sku_id"],
            "item_name": i.get("item_name"),
            "category": i.get("category"),
            "tier": i["tier"],
            "demand_class": src.get("demand_class"),
            "forecast_status": src.get("status"),
            "status": i["status"],
            "current_stock": i["current_stock"],
            "forecast_7d": i["forecast_7d"],
            "daily_rate": i["daily_rate"],
            "days_left": i["days_left"],
            "safety_stock": i["safety_stock"],
            "reorder_point": i["reorder_point"],
            "target_stock": i["target_stock"],
            "suggested_order": i["suggested_order"],
            "sold_days_56": src.get("sold_days_56"),
            "qty_56": src.get("qty_56"),
            "max_weekly_qty_8w": src.get("max_weekly_qty_8w"),
            "last_sale_date": src.get("last_sale_date"),
            "summary": i["summary"],
            "flags": i["flags"],
        })
    return {
        "origin_date": str(result["origin_date"]) if result.get("origin_date") else None,
        "is_mock": is_mock_forecast or is_mock_stock,
        "is_mock_stock": is_mock_stock,
        "params_used": result["params_used"],
        "counts": counts,
        "items": compact_items,
    }
