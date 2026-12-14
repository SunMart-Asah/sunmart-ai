"""Stateless 7-day forecast computation from 56-day sales history."""
from __future__ import annotations

import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from sunmart_forecast.features.build import demand_class, make_features, tier_of
from sunmart_forecast.models.xgboost_model import load_xgboost, predict_xgboost

REPO_ROOT = Path(__file__).resolve().parents[3]
INACTIVE_DAYS_THRESHOLD = 30


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration from explicit path, env var, or repo default."""
    cfg_path = Path(path or os.getenv("SUNMART_CONFIG_PATH") or (REPO_ROOT / "configs/config.yaml"))
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def load_runtime_model(cfg: dict[str, Any], model_dir: str | Path | None = None) -> dict[str, Any]:
    """Load serialized XGBoost model and metadata once at API startup."""
    resolved = Path(
        model_dir
        or os.getenv("SUNMART_MODEL_DIR")
        or (REPO_ROOT / cfg["path"]["models"] / "xgboost_final")
    )
    meta = json.loads((resolved / "metadata.json").read_text(encoding="utf-8"))
    trained = load_xgboost(resolved)
    last_origin = meta.get("last_train_origin", "unknown")
    return {
        "trained": trained,
        "model_version": f"xgboost_tweedie_{last_origin}",
        "last_train_origin": last_origin,
    }


def _build_wide_window(
    start_date: date,
    as_of_date: date,
    sales: list[dict[str, Any]],
    product_skus: list[str] | None,
    lookback: int,
) -> pd.DataFrame:
    """Validate 56-day sales input and pivot into a dense SKU x date table."""
    expected_start = as_of_date - timedelta(days=lookback - 1)
    if start_date != expected_start:
        raise ValueError(
            f"start_date harus tepat {lookback - 1} hari sebelum as_of_date ({expected_start}), dapat {start_date}"
        )

    all_dates = pd.date_range(start_date, as_of_date, freq="D")
    requested_skus = {str(s) for s in (product_skus or [])}

    if not sales:
        if not requested_skus:
            return pd.DataFrame(index=pd.Index([], name="sku_id"), columns=all_dates, dtype=float)
        return pd.DataFrame(0.0, index=pd.Index(sorted(requested_skus), name="sku_id"), columns=all_dates)

    df = pd.DataFrame(sales)
    df["sku_id"] = df["sku_id"].astype(str)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()

    if (df["date"] > pd.Timestamp(as_of_date)).any():
        raise ValueError("Data penjualan melewati as_of_date tidak diizinkan (bocor masa depan)")
    if (df["date"] < pd.Timestamp(start_date)).any():
        raise ValueError("Data penjualan lebih lama dari start_date tidak diizinkan")
    if (df["qty"] < 0).any():
        raise ValueError("qty penjualan tidak boleh negatif")
    if df.duplicated(subset=["sku_id", "date"]).any():
        raise ValueError("Terdapat duplikat baris untuk pasangan (sku_id, date) yang sama")

    all_skus = sorted(requested_skus | set(df["sku_id"].unique()))
    wide = df.pivot(index="sku_id", columns="date", values="qty")
    wide = wide.reindex(index=all_skus, columns=all_dates, fill_value=0.0).fillna(0.0)
    return wide.astype(float)


def run_forecast(
    as_of_date: date,
    start_date: date,
    sales: list[dict[str, Any]],
    cfg: dict[str, Any],
    model_bundle: dict[str, Any],
    products: list[dict[str, Any]] | None = None,
    history_days: int | None = None,
) -> dict[str, Any]:
    """Produce 7-day forecasts for Tier A and deterministic statuses for Tier B/C."""
    lookback = int(cfg["jendela_riwayat_hari"])
    horizon = int(cfg["horizon_hari"])
    tier_cfg = cfg["tier_sku_56_hari"]
    origin_date = as_of_date + timedelta(days=1)

    product_map = {str(p["sku_id"]): p for p in (products or [])}
    wide = _build_wide_window(start_date, as_of_date, sales, list(product_map) or None, lookback)
    if len(wide) == 0:
        return {
            "origin_date": origin_date,
            "horizon_days": horizon,
            "model_version": model_bundle["model_version"],
            "generated_at": datetime.now(timezone.utc),
            "items": [],
        }

    feats = make_features(wide, pd.Timestamp(origin_date), horizon)
    tiers = tier_of(feats["sold_days_56"], tier_cfg["a_min_hari_terjual"], tier_cfg["b_min_hari_terjual"])
    dclasses = demand_class(wide)
    preds = predict_xgboost(model_bundle["trained"], feats)

    insufficient_store_history = history_days is not None and history_days < lookback
    items: list[dict[str, Any]] = []

    for idx, sku_id in enumerate(feats.index):
        sold_days = int(feats["sold_days_56"].iloc[idx])
        days_since = int(feats["days_since_last_sale"].iloc[idx])
        last_sale = None if sold_days == 0 else (as_of_date - timedelta(days=days_since))
        tier = str(tiers[idx])
        dclass = str(dclasses.iloc[idx])
        qty_56 = float(feats["qty_sum_56"].iloc[idx])
        max_w = float(feats["max_weekly_qty_8w"].iloc[idx])
        meta = product_map.get(str(sku_id), {})

        if insufficient_store_history or tier == "C":
            status = "riwayat_kurang"
            forecast_7d = None
        elif days_since >= INACTIVE_DAYS_THRESHOLD:
            status = "tidak_laku_30_hari"
            forecast_7d = None
        elif tier == "B":
            status = "tidak_menentu"
            forecast_7d = None
        else:
            status = "ok"
            forecast_7d = round(float(preds[idx]), 2)

        items.append({
            "sku_id": str(sku_id),
            "item_name": meta.get("item_name"),
            "category": meta.get("category"),
            "tier": tier,
            "demand_class": dclass,
            "forecast_7d": forecast_7d,
            "status": status,
            "sold_days_56": sold_days,
            "qty_56": round(qty_56, 2),
            "max_weekly_qty_8w": round(max_w, 2),
            "last_sale_date": last_sale,
        })

    return {
        "origin_date": origin_date,
        "horizon_days": horizon,
        "model_version": model_bundle["model_version"],
        "generated_at": datetime.now(timezone.utc),
        "items": items,
    }
