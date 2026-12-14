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


def run_restock(
    items: list[dict[str, Any]],
    forecast_meta: dict[str, Any],
    cfg: dict[str, Any],
    req_params: dict[str, Any] | None = None,
    as_of_date: date | None = None,
) -> dict[str, Any]:
    """Compute deterministic restock suggestions for Tier A, Tier B, and Tier C SKUs."""
    params = resolve_params(req_params, cfg)
    quantiles_cfg = cfg["restock"]["safety_quantiles"]
    origin_date = forecast_meta["origin_date"]
    ref_date = as_of_date or origin_date
    forecast_stale = (ref_date - origin_date).days > params["stale_forecast_days"]

    out_items: list[dict[str, Any]] = []
    for item in items:
        tier = item["tier"]
        stock = float(item["current_stock"])
        reliability = item.get("stock_reliability", "Terverifikasi")
        item_status = item.get("status")
        forecast_7d = item.get("forecast_7d")

        flags: list[str] = []
        reasons: list[str] = []

        if stock < 0 or reliability == "Perlu diverifikasi":
            flags.append("stock_unreliable")
            reasons.append("lakukan_stock_opname")
        if forecast_stale:
            flags.append("stale_forecast")

        if item_status == "tidak_laku_30_hari" or tier == "C":
            suggested_order = 0
            if stock <= 0:
                status = "Cek manual"
                flags.append("manual_check")
                reasons.append("stok_habis_cek_manual")
            else:
                status = "Aman"
                reasons.append("tanpa_usulan_restock")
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
                "suggested_order": suggested_order,
                "status": status,
                "flags": flags,
                "reason_codes": reasons,
            })
            continue

        if tier == "B":
            flags.append("rough_estimate_tier_b")
            qty_56 = item.get("qty_56")
            if qty_56 is not None:
                min_stock = math.ceil(float(qty_56) / 4.0)
                reasons.append("stok_minimum_rata2_2_minggu")
            elif item.get("max_weekly_qty_8w") is not None:
                min_stock = math.ceil(float(item["max_weekly_qty_8w"]))
                flags.append("fallback_max_weekly")
                reasons.append("stok_minimum_max_mingguan")
            else:
                min_stock = 0
                flags.append("missing_qty_56")

            suggested_order = max(0, math.ceil(min_stock - stock))
            if stock <= 0:
                status = "Kritis"
                reasons.append("stok_kosong")
            elif stock < min_stock:
                status = "Segera restock"
                reasons.append("dibawah_stok_minimum")
            else:
                status = "Aman"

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
                "flags": flags,
                "reason_codes": reasons,
            })
            continue

        # Tier A
        if forecast_7d is None:
            flags.append("missing_forecast_7d")
            status = "Cek manual" if stock <= 0 else "Aman"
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
                "flags": flags,
                "reason_codes": reasons + ["forecast_kosong"],
            })
            continue

        f7 = float(forecast_7d)
        daily_rate = f7 / 7.0
        cov_days = params["coverage_days"]
        if cov_days != 7:
            flags.append("coverage_extrapolated")

        expected_demand = daily_rate * cov_days
        safety_stock = _compute_tier_a_safety(f7, item.get("demand_class"), params, quantiles_cfg, flags)
        target_stock = expected_demand + safety_stock
        reorder_point = daily_rate * params["lead_time_days"] + safety_stock
        days_left = (stock / daily_rate) if daily_rate > 0 else None
        suggested_order = max(0, math.ceil(target_stock - stock))

        if stock <= 0 or (days_left is not None and days_left <= params["lead_time_days"]):
            status = "Kritis"
            reasons.append("stok_habis_sebelum_kiriman")
        elif stock <= reorder_point:
            status = "Segera restock"
            reasons.append("dibawah_reorder_point")
        else:
            status = "Aman"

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
            "flags": flags,
            "reason_codes": reasons,
        })

    params_used = {k: v for k, v in params.items() if k != "service_level_key"}
    return {
        "items": out_items,
        "params_used": params_used,
        "model_version": forecast_meta["model_version"],
        "origin_date": origin_date,
    }
