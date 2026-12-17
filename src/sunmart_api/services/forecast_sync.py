"""Sales sync pipeline pulling `/ml/products` + `/ml/sales` and running 7-day forecast."""
from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, timedelta, timezone, tzinfo
import threading
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from sunmart_agent.tools.backend_client import backend_headers, fetch_all_products
from sunmart_api.config import backend_settings, model_dir_setting
from sunmart_api.services.forecast import load_config, load_runtime_model, run_forecast
from sunmart_api.services.forecast_store import save_forecast_snapshot
from sunmart_api.services.restock import (
    build_restock_inputs_from_products,
    run_restock,
    sort_restock_items,
    summarize_restock_counts,
)

SALES_PAGE_SIZE = 10000
MAX_SALES_PAGES = 200

try:
    WIB_TZ: tzinfo = ZoneInfo("Asia/Jakarta")
except Exception:
    WIB_TZ = timezone(timedelta(hours=7), name="WIB")

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, dict[str, Any]] = {}
_SYNC_LOCK = threading.Lock()


def now_wib() -> datetime:
    """Return current timezone-aware datetime in Asia/Jakarta (WIB)."""
    return datetime.now(WIB_TZ)


def yesterday_wib() -> date:
    """Return yesterday's calendar date in Asia/Jakarta (WIB)."""
    return now_wib().date() - timedelta(days=1)


def _cached_runtime_model(cfg: dict[str, Any]) -> dict[str, Any]:
    key = str(model_dir_setting(cfg))
    with _MODEL_LOCK:
        bundle = _MODEL_CACHE.get(key)
        if bundle is None:
            bundle = load_runtime_model(cfg)
            _MODEL_CACHE[key] = bundle
        return bundle


def fetch_sales_window(
    as_of_date: date,
    lookback_days: int = 56,
    horizon_days: int = 7,
    client: httpx.Client | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Paginate `GET {base_url}/ml/sales` completely and aggregate daily qty in `[start .. as_of_date]`."""
    base_url, token = backend_settings()
    if not base_url:
        raise RuntimeError("Layanan backend toko belum dikonfigurasi untuk menarik data penjualan.")

    expected_start = as_of_date - timedelta(days=lookback_days - 1)
    raw_rows: list[dict[str, Any]] = []
    expected_total: int | None = None

    owns_client = client is None
    http = client or httpx.Client(timeout=45.0)
    try:
        for page in range(1, MAX_SALES_PAGES + 1):
            resp = http.get(
                f"{base_url}/ml/sales",
                params={
                    "origin_date": str(as_of_date),
                    "days": lookback_days,
                    "horizon": horizon_days,
                    "granularity": "daily",
                    "page": page,
                    "size": SALES_PAGE_SIZE,
                },
                headers=backend_headers(token),
            )
            resp.raise_for_status()
            payload = resp.json()
            if payload.get("total") is not None:
                expected_total = int(payload["total"])
            batch = payload.get("items") or []
            raw_rows.extend(batch)

            if expected_total is not None and len(raw_rows) >= expected_total:
                break
            if not batch:
                break
            if expected_total is None and len(batch) < SALES_PAGE_SIZE:
                break
        else:
            raise RuntimeError("Jumlah halaman /ml/sales melebihi batas aman paginasi.")
    finally:
        if owns_client:
            http.close()

    if expected_total is not None and len(raw_rows) < expected_total:
        raise RuntimeError(
            f"Data penjualan tidak lengkap: hanya menerima {len(raw_rows)} dari {expected_total} baris."
        )

    daily_qty: dict[tuple[str, date], float] = defaultdict(float)
    for row in raw_rows:
        sku = str(row.get("sku") or row.get("sku_id") or "").strip()
        raw_date = str(row.get("date") or "")[:10]
        if not sku or not raw_date:
            continue
        row_date = date.fromisoformat(raw_date)
        if expected_start <= row_date <= as_of_date:
            daily_qty[(sku, row_date)] += float(row.get("qty") or 0.0)

    aggregated = [
        {"sku_id": sku, "date": row_date, "qty": max(0.0, round(qty, 4))}
        for (sku, row_date), qty in sorted(daily_qty.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    ]
    return aggregated, len(raw_rows)


def sync_and_run_forecast(
    as_of_date: date | None = None,
    cfg: dict[str, Any] | None = None,
    model_bundle: dict[str, Any] | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Pull `/ml/products` + `/ml/sales`, run 7-day forecast, save to Supabase, and summarize critical stock."""
    if not _SYNC_LOCK.acquire(blocking=False):
        raise RuntimeError("Sinkronisasi forecast sedang berjalan. Tunggu beberapa saat lalu coba lagi.")

    try:
        active_cfg = cfg or load_config()
        bundle = model_bundle or _cached_runtime_model(active_cfg)
        target_as_of = as_of_date or yesterday_wib()
        lookback = int(active_cfg["jendela_riwayat_hari"])
        horizon = int(active_cfg["horizon_hari"])
        start_date = target_as_of - timedelta(days=lookback - 1)

        try:
            products = fetch_all_products(client=client, force_refresh=True)
            sales_rows, raw_count = fetch_sales_window(
                target_as_of,
                lookback_days=lookback,
                horizon_days=horizon,
                client=client,
            )
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(f"Layanan backend mengembalikan HTTP {exc.response.status_code}.") from exc
        except httpx.HTTPError as exc:
            raise RuntimeError("Gagal menghubungi layanan backend untuk sinkronisasi data.") from exc

        product_meta = [
            {
                "sku_id": p["sku_id"],
                "item_name": p.get("name"),
                "category": p.get("category"),
            }
            for p in products
            if p.get("sku_id")
        ]

        fc_result = run_forecast(
            as_of_date=target_as_of,
            start_date=start_date,
            sales=sales_rows,
            cfg=active_cfg,
            model_bundle=bundle,
            products=product_meta,
        )
        saved = save_forecast_snapshot(fc_result, target_as_of, client=client)

        fc_items = fc_result["items"]
        tier_counts = {t: sum(1 for it in fc_items if it["tier"] == t) for t in ("A", "B", "C")}
        status_counts = {
            st: sum(1 for it in fc_items if it["status"] == st)
            for st in ("ok", "tidak_menentu", "riwayat_kurang", "tidak_laku_30_hari")
        }

        ab_candidates = [it for it in fc_items if it["tier"] in {"A", "B"}]
        if ab_candidates:
            restock_inputs = build_restock_inputs_from_products(ab_candidates, products)
            restock_out = run_restock(
                items=restock_inputs,
                origin_date=fc_result["origin_date"],
                cfg=active_cfg,
            )
            restock_counts = summarize_restock_counts(restock_out["items"])
            urgent = [
                it for it in sort_restock_items(restock_out["items"])
                if it["status"] in {"Kritis", "Segera restock", "Cek manual"}
            ]
            top_critical = [
                {
                    "sku_id": it["sku_id"],
                    "item_name": it.get("item_name"),
                    "tier": it["tier"],
                    "status": it["status"],
                    "current_stock": it["current_stock"],
                    "forecast_7d": it["forecast_7d"],
                    "suggested_order": it["suggested_order"],
                }
                for it in urgent[:5]
            ]
        else:
            restock_counts = summarize_restock_counts([])
            top_critical = []

        return {
            "as_of_date": str(target_as_of),
            "origin_date": str(fc_result["origin_date"]),
            "model_version": fc_result["model_version"],
            "saved_to_store": saved,
            "sales_rows_fetched": raw_count,
            "sales_rows_used": len(sales_rows),
            "total_skus": len(fc_items),
            "tier_counts": tier_counts,
            "status_counts": status_counts,
            "restock_counts": restock_counts,
            "top_critical": top_critical,
        }
    finally:
        _SYNC_LOCK.release()


def format_sync_summary_text(summary: dict[str, Any], trigger_label: str = "Manual") -> str:
    """Format forecast sync outcome into concise plain Indonesian text for Telegram admins."""
    tc = summary["tier_counts"]
    rc = summary["restock_counts"]
    saved_txt = "Tersimpan ke Supabase" if summary["saved_to_store"] else "Selesai (Supabase belum terkonfigurasi)"
    lines = [
        f"Sinkronisasi Forecast ({trigger_label}) selesai.",
        f"- Periode penjualan hingga: {summary['as_of_date']} | Origin forecast: {summary['origin_date']}",
        f"- Penyimpanan: {saved_txt}",
        f"- Total SKU: {summary['total_skus']} (Tier A: {tc['A']}, B: {tc['B']}, C: {tc['C']})",
        f"- Baris penjualan ditarik: {summary['sales_rows_fetched']} ({summary['sales_rows_used']} baris harian aktif)",
        (
            f"- Ringkasan restock Tier A+B ({rc['total_evaluated']} SKU): "
            f"Kritis {rc['kritis']}, Segera restock {rc['segera_restock']}, "
            f"Cek manual {rc['cek_manual']}, Aman {rc['aman']}, Perlu opname {rc['perlu_opname']}"
        ),
    ]
    top = summary.get("top_critical") or []
    if top:
        lines.append("")
        lines.append("Prioritas teratas:")
        for idx, it in enumerate(top, start=1):
            label = it.get("item_name") or it["sku_id"]
            lines.append(
                f"{idx}. {label} ({it['sku_id']}) | {it['status']} | "
                f"Stok: {it['current_stock']:g} unit | Saran beli: {it['suggested_order']} unit"
            )
    return "\n".join(lines)
