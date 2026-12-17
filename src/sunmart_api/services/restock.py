"""Deterministic restock recommendation rules (in smallest base units)."""
from __future__ import annotations

import math
from datetime import date
from typing import Any


def resolve_params(req_params: dict[str, Any] | None, cfg: dict[str, Any]) -> dict[str, Any]:
    """Merge default restock config with request overrides and validate ranges."""
    defaults = cfg["restock"]
    req = req_params or {}

    safety_mode = req.get("safety_mode") or defaults["safety_mode"]
    service_level = float(req["service_level"]) if req.get("service_level") is not None else float(defaults["service_level"])
    safety_percent = float(req["safety_percent"]) if req.get("safety_percent") is not None else float(defaults["safety_percent"])
    lead_time_days = int(req["lead_time_days"]) if req.get("lead_time_days") is not None else int(defaults["lead_time_days"])
    review_period_days = (
        int(req["review_period_days"]) if req.get("review_period_days") is not None else int(defaults["review_period_days"])
    )

    quantiles = defaults["safety_quantiles"]
    sl_key = next((k for k in quantiles if abs(float(k) - service_level) < 1e-9), None)
    if safety_mode == "service_level" and sl_key is None:
        valid_sls = [float(k) for k in quantiles]
        raise ValueError(f"service_level harus salah satu dari {valid_sls}, dapat {service_level}")

    return {
        "safety_mode": safety_mode,
        "service_level": service_level,
        "service_level_key": sl_key,
        "safety_percent": safety_percent,
        "lead_time_days": lead_time_days,
        "lead_time_is_assumption": req.get("lead_time_days") is None,
        "review_period_days": review_period_days,
        "coverage_days": lead_time_days + review_period_days,
        "stale_forecast_days": int(defaults.get("stale_forecast_days", 7)),
    }


def _compute_tier_a_safety(
    forecast_7d: float,
    demand_class: str | None,
    params: dict[str, Any],
    quantiles_cfg: dict[str, Any],
    flags: list[str],
) -> float:
    """Calculate Tier A safety stock using validation blend_50_50 quantiles per demand_class."""
    if params["safety_mode"] == "percent":
        return params["safety_percent"] * forecast_7d

    sl_table = quantiles_cfg[params["service_level_key"]]
    dc = demand_class if demand_class in sl_table else None
    if dc is None:
        dc = "lumpy"
        flags.append("missing_demand_class_fallback")

    q = sl_table[dc]
    scale = math.sqrt(params["coverage_days"] / 7.0)
    ss_rel = float(q["rel"]) * max(forecast_7d, 1.0) * scale
    ss_abs = float(q["abs"]) * scale
    return 0.5 * ss_rel + 0.5 * ss_abs


def _with_warning_notes(base: str, flags: list[str]) -> str:
    """Append human-readable action warning when stock reliability is flagged."""
    if "stock_unreliable" in flags:
        return f"{base} Catatan: stok tidak andal, lakukan stock opname."
    return base


def run_restock(
    items: list[dict[str, Any]],
    origin_date: date | None,
    cfg: dict[str, Any],
    req_params: dict[str, Any] | None = None,
    as_of_date: date | None = None,
) -> dict[str, Any]:
    """Compute deterministic restock suggestions for Tier A, Tier B, and Tier C SKUs."""
    params = resolve_params(req_params, cfg)
    quantiles_cfg = cfg["restock"]["safety_quantiles"]
    ref_date = as_of_date or origin_date
    forecast_age_days = (ref_date - origin_date).days if (origin_date is not None and ref_date is not None) else 0
    is_outdated = forecast_age_days > params["stale_forecast_days"]
    warning = (
        f"Data forecast sudah berumur {forecast_age_days} hari (per {origin_date}). "
        "Perbarui forecast jika ada data penjualan baru."
        if is_outdated
        else None
    )

    out_items: list[dict[str, Any]] = []
    for item in items:
        tier = item["tier"]
        stock = float(item["current_stock"])
        reliability = item.get("stock_reliability", "Terverifikasi")
        item_status = item.get("status")
        forecast_7d = item.get("forecast_7d")

        flags: list[str] = []
        if stock < 0 or reliability == "Perlu diverifikasi":
            flags.append("stock_unreliable")

        if item_status == "tidak_laku_30_hari" or tier == "C":
            if stock <= 0:
                status = "Cek manual"
                flags.append("manual_check")
                summary = "Riwayat penjualan masih sedikit atau tidak laku >=30 hari dan stok habis/minus; cek fisik secara manual."
            else:
                status = "Aman"
                summary = "Riwayat penjualan masih sedikit atau tidak laku >=30 hari; belum perlu restock otomatis."
            out_items.append({
                "sku_id": item["sku_id"],
                "item_name": item.get("item_name"),
                "category": item.get("category"),
                "tier": tier,
                "current_stock": stock,
                "forecast_7d": None,
                "daily_rate": None,
                "days_left": None,
                "safety_stock": None,
                "target_stock": None,
                "reorder_point": None,
                "suggested_order": 0,
                "status": status,
                "summary": _with_warning_notes(summary, flags),
                "flags": flags,
            })
            continue

        if tier == "B":
            flags.append("rough_estimate_tier_b")
            qty_56 = item.get("qty_56")
            if qty_56 is not None:
                min_stock = math.ceil(float(qty_56) / 4.0)
                patokan = f"rata-rata 2 minggu ({min_stock} unit)"
            elif item.get("max_weekly_qty_8w") is not None:
                min_stock = math.ceil(float(item["max_weekly_qty_8w"]))
                flags.append("fallback_max_weekly")
                patokan = f"penjualan mingguan tertinggi ({min_stock} unit)"
            else:
                min_stock = 0
                flags.append("missing_qty_56")
                patokan = "tanpa riwayat cukup"

            suggested_order = max(0, math.ceil(min_stock - stock))
            if stock <= 0:
                status = "Kritis"
                summary = f"Stok habis/minus dari estimasi kasar Tier B ({patokan}); disarankan beli {suggested_order} unit."
            elif stock < min_stock:
                status = "Segera restock"
                summary = f"Stok ({stock:g} unit) di bawah estimasi kasar Tier B ({patokan}); disarankan beli {suggested_order} unit."
            else:
                status = "Aman"
                summary = f"Stok ({stock:g} unit) masih mencukupi estimasi kasar Tier B ({patokan})."

            out_items.append({
                "sku_id": item["sku_id"],
                "item_name": item.get("item_name"),
                "category": item.get("category"),
                "tier": tier,
                "current_stock": stock,
                "forecast_7d": None,
                "daily_rate": None,
                "days_left": None,
                "safety_stock": None,
                "target_stock": float(min_stock),
                "reorder_point": float(min_stock),
                "suggested_order": suggested_order,
                "status": status,
                "summary": _with_warning_notes(summary, flags),
                "flags": flags,
            })
            continue

        # Tier A
        if forecast_7d is None:
            flags.append("missing_forecast_7d")
            status = "Cek manual" if stock <= 0 else "Aman"
            summary = (
                "Nilai forecast belum tersedia untuk Tier A dan stok habis/minus; cek manual."
                if stock <= 0
                else "Nilai forecast belum tersedia untuk Tier A; belum ada usulan beli."
            )
            out_items.append({
                "sku_id": item["sku_id"],
                "item_name": item.get("item_name"),
                "category": item.get("category"),
                "tier": tier,
                "current_stock": stock,
                "forecast_7d": None,
                "daily_rate": None,
                "days_left": None,
                "safety_stock": None,
                "target_stock": None,
                "reorder_point": None,
                "suggested_order": 0,
                "status": status,
                "summary": _with_warning_notes(summary, flags),
                "flags": flags,
            })
            continue

        f7 = float(forecast_7d)
        daily_rate = f7 / 7.0
        cov_days = params["coverage_days"]
        expected_demand = daily_rate * cov_days
        safety_stock = _compute_tier_a_safety(f7, item.get("demand_class"), params, quantiles_cfg, flags)
        target_stock = expected_demand + safety_stock
        reorder_point = daily_rate * params["lead_time_days"] + safety_stock
        days_left = (stock / daily_rate) if daily_rate > 0 else None
        suggested_order = max(0, math.ceil(target_stock - stock))
        sisa_txt = f"±{days_left:.1f} hari" if days_left is not None else "aman (ramalan 0)"

        if stock <= 0 or (days_left is not None and days_left <= params["lead_time_days"]):
            status = "Kritis"
            if stock <= 0:
                summary = f"Stok habis/minus dengan perkiraan permintaan {f7:.1f} unit/7 hari; disarankan beli {suggested_order} unit."
            else:
                summary = (
                    f"Stok tersisa {sisa_txt}, berisiko habis sebelum kiriman tiba "
                    f"(lead time {params['lead_time_days']} hari); disarankan beli {suggested_order} unit."
                )
        elif stock <= reorder_point:
            status = "Segera restock"
            summary = (
                f"Stok ({stock:g} unit, {sisa_txt}) sudah menyentuh batas pesan ulang "
                f"({reorder_point:.1f} unit); disarankan beli {suggested_order} unit."
            )
        else:
            status = "Aman"
            if suggested_order > 0:
                summary = (
                    f"Stok ({stock:g} unit, {sisa_txt}) di atas batas pesan ulang ({reorder_point:.1f} unit); "
                    f"bisa tambah {suggested_order} unit jika ingin penuh ke target ({target_stock:.1f} unit)."
                )
            else:
                summary = f"Stok ({stock:g} unit, {sisa_txt}) cukup penuh di atas target ({target_stock:.1f} unit); belum perlu beli."

        out_items.append({
            "sku_id": item["sku_id"],
            "item_name": item.get("item_name"),
            "category": item.get("category"),
            "tier": tier,
            "current_stock": stock,
            "forecast_7d": round(f7, 2),
            "daily_rate": round(daily_rate, 3),
            "days_left": round(days_left, 2) if days_left is not None else None,
            "safety_stock": round(safety_stock, 2),
            "target_stock": round(target_stock, 2),
            "reorder_point": round(reorder_point, 2),
            "suggested_order": suggested_order,
            "status": status,
            "summary": _with_warning_notes(summary, flags),
            "flags": flags,
        })

    params_used = {k: v for k, v in params.items() if k != "service_level_key"}
    return {
        "origin_date": origin_date,
        "is_forecast_outdated": is_outdated,
        "warning": warning,
        "items": out_items,
        "params_used": params_used,
    }


STATUS_PRIORITY = {"Kritis": 0, "Segera restock": 1, "Cek manual": 2, "Aman": 3}


def build_restock_inputs_from_products(
    candidates: list[dict[str, Any]],
    products: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Join forecast candidates with product stock rows using sku_id first, then barcode."""
    by_sku: dict[str, dict[str, Any]] = {}
    by_barcode: dict[str, dict[str, Any]] = {}
    for prod in products:
        sku = str(prod.get("sku_id", "")).strip()
        barcode = str(prod.get("barcode", "")).strip()
        if sku:
            by_sku[sku] = prod
        if barcode:
            by_barcode[barcode] = prod

    inputs: list[dict[str, Any]] = []
    for c in candidates:
        sku = str(c["sku_id"])
        st = by_sku.get(sku) or by_barcode.get(sku)
        if st is not None:
            cur_stock = float(st.get("current_stock", 0.0))
            reliability = "Perlu diverifikasi" if cur_stock < 0 else "Terverifikasi"
        else:
            cur_stock = 0.0
            reliability = "Belum pernah dicek"

        inputs.append({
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
    return inputs


def summarize_restock_counts(items: list[dict[str, Any]]) -> dict[str, int]:
    """Count evaluated restock items by operational status and stock_unreliable flag."""
    return {
        "total_evaluated": len(items),
        "kritis": sum(1 for i in items if i["status"] == "Kritis"),
        "segera_restock": sum(1 for i in items if i["status"] == "Segera restock"),
        "cek_manual": sum(1 for i in items if i["status"] == "Cek manual"),
        "aman": sum(1 for i in items if i["status"] == "Aman"),
        "perlu_opname": sum(1 for i in items if "stock_unreliable" in i["flags"]),
    }


def sort_restock_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort restock outputs by urgency status, fewest days remaining, and order quantity."""
    return sorted(
        items,
        key=lambda i: (
            STATUS_PRIORITY.get(i["status"], 9),
            i["days_left"] if i["days_left"] is not None else 9999.0,
            -int(i["suggested_order"]),
        ),
    )
