"""2-sheet Excel (.xlsx) generator for Restock Prioritas & Forecast 7 Hari."""
from __future__ import annotations

from datetime import date
import io
from typing import Any

import httpx
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from sunmart_agent.tools.backend_client import fetch_all_products
from sunmart_agent.tools.mock_inventory import (
    MOCK_FORECAST_DEFAULTS,
    build_mock_restock_inputs,
    default_mock_origin,
)
from sunmart_api.config import backend_settings
from sunmart_api.services.forecast import load_config
from sunmart_api.services.forecast_store import SupabaseConfigError, fetch_all_forecast_items
from sunmart_api.services.restock import (
    build_restock_inputs_from_products,
    run_restock,
    sort_restock_items,
    summarize_restock_counts,
)

_HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
_HEADER_FONT = Font(bold=True, color="FFFFFF")
_STATUS_FILLS = {
    "Kritis": PatternFill(start_color="FDECEA", end_color="FDECEA", fill_type="solid"),
    "Segera restock": PatternFill(start_color="FFF4E5", end_color="FFF4E5", fill_type="solid"),
    "Cek manual": PatternFill(start_color="F3F4F6", end_color="F3F4F6", fill_type="solid"),
}


def _style_sheet_table(ws: Any, headers: list[str], rows: list[list[Any]], status_col_idx: int | None = None) -> None:
    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = _HEADER_FILL
        cell.font = _HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for r_idx, row_vals in enumerate(rows, start=2):
        ws.append(row_vals)
        status_val = str(row_vals[status_col_idx - 1]) if status_col_idx else ""
        row_fill = _STATUS_FILLS.get(status_val)
        for c_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=r_idx, column=c_idx)
            if row_fill is not None:
                cell.fill = row_fill

    ws.freeze_panes = "A2"
    if rows:
        ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{len(rows) + 1}"

    for c_idx in range(1, len(headers) + 1):
        max_len = max(
            [len(str(ws.cell(row=r, column=c_idx).value or "")) for r in range(1, len(rows) + 2)],
            default=10,
        )
        ws.column_dimensions[get_column_letter(c_idx)].width = min(max(max_len + 3, 12), 45)


def build_restock_forecast_excel(
    restock_items: list[dict[str, Any]],
    forecast_items: list[dict[str, Any]],
    origin_date: date,
    model_version: str | None = None,
) -> bytes:
    """Render a 2-sheet `.xlsx` workbook (`Restock Prioritas` & `Forecast 7 Hari`)."""
    wb = Workbook()

    ws_restock = wb.active
    ws_restock.title = "Restock Prioritas"
    restock_headers = [
        "No",
        "SKU",
        "Nama Produk",
        "Kategori",
        "Tier",
        "Demand Class",
        "Status Restock",
        "Stok Kini",
        "Sisa Hari",
        "Forecast 7h",
        "Safety Stock",
        "Reorder Point",
        "Target Stok",
        "Saran Beli",
        "Terjual 56h",
        "Maks Mingguan 8w",
        "Flags",
        "Ringkasan",
    ]
    restock_rows = [
        [
            idx,
            it["sku_id"],
            it.get("item_name") or "-",
            it.get("category") or "-",
            it["tier"],
            it.get("demand_class") or "-",
            it["status"],
            it["current_stock"],
            it.get("days_left"),
            it.get("forecast_7d"),
            it.get("safety_stock"),
            it.get("reorder_point"),
            it.get("target_stock"),
            it["suggested_order"],
            it.get("qty_56"),
            it.get("max_weekly_qty_8w"),
            ", ".join(it.get("flags") or []),
            it.get("summary") or "",
        ]
        for idx, it in enumerate(restock_items, start=1)
    ]
    _style_sheet_table(ws_restock, restock_headers, restock_rows, status_col_idx=7)

    ws_forecast = wb.create_sheet(title="Forecast 7 Hari")
    forecast_headers = [
        "No",
        "SKU",
        "Nama Produk",
        "Kategori",
        "Tier",
        "Demand Class",
        "Status Forecast",
        "Forecast 7h",
        "Hari Terjual (56h)",
        "Total Qty (56h)",
        "Maks Mingguan (8w)",
        "Penjualan Terakhir",
        "Origin Date",
        "Model Version",
    ]
    origin_str = str(origin_date)
    model_str = model_version or "-"
    forecast_rows = [
        [
            idx,
            it["sku_id"],
            it.get("item_name") or "-",
            it.get("category") or "-",
            it["tier"],
            it.get("demand_class") or "-",
            it.get("status") or "-",
            it.get("forecast_7d"),
            it.get("sold_days_56"),
            it.get("qty_56"),
            it.get("max_weekly_qty_8w"),
            str(it["last_sale_date"]) if it.get("last_sale_date") else "-",
            origin_str,
            model_str,
        ]
        for idx, it in enumerate(forecast_items, start=1)
    ]
    _style_sheet_table(ws_forecast, forecast_headers, forecast_rows)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def generate_restock_export(
    origin_date: date | None = None,
    status_filter: str = "semua",
    cfg: dict[str, Any] | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Load forecast + stock data, evaluate restock, and return 2-sheet `.xlsx` payload & metadata."""
    active_cfg = cfg or load_config()
    is_mock_forecast = False
    model_version: str | None = None

    try:
        fc_data = fetch_all_forecast_items(origin_date=origin_date, client=client)
        all_fc_rows = fc_data["items"]
        snap_origin = fc_data["origin_date"] or origin_date
        model_version = fc_data.get("model_version")
        if not all_fc_rows:
            if origin_date is not None:
                raise ValueError(f"Snapshot forecast untuk origin_date {origin_date} tidak ditemukan.")
            all_fc_rows = list(MOCK_FORECAST_DEFAULTS)
            snap_origin = default_mock_origin()
            model_version = "mock_simulation"
            is_mock_forecast = True
    except SupabaseConfigError:
        if origin_date is not None and origin_date != default_mock_origin():
            raise ValueError(f"Snapshot forecast untuk origin_date {origin_date} belum tersedia (database belum aktif).")
        all_fc_rows = list(MOCK_FORECAST_DEFAULTS)
        snap_origin = default_mock_origin()
        model_version = "mock_simulation"
        is_mock_forecast = True

    ab_candidates = [r for r in all_fc_rows if r.get("tier") in {"A", "B"}]
    base_url, _ = backend_settings()
    is_mock_stock = not bool(base_url)

    if ab_candidates:
        if is_mock_stock:
            restock_inputs = build_mock_restock_inputs(ab_candidates)
        else:
            try:
                products = fetch_all_products(client=client)
            except httpx.HTTPError as exc:
                raise RuntimeError("Gagal mengambil data stok terkini dari layanan backend.") from exc
            restock_inputs = build_restock_inputs_from_products(ab_candidates, products)

        evaluated = run_restock(items=restock_inputs, origin_date=snap_origin, cfg=active_cfg)
        all_restock = evaluated["items"]
    else:
        all_restock = []

    counts = summarize_restock_counts(all_restock)
    fc_by_sku = {str(r["sku_id"]): r for r in all_fc_rows}

    sf = (status_filter or "semua").strip().lower()
    if sf == "prioritas":
        filtered = [i for i in all_restock if i["status"] in {"Kritis", "Segera restock", "Cek manual"}]
    elif sf != "semua":
        filtered = [i for i in all_restock if i["status"].lower() == sf]
    else:
        filtered = list(all_restock)

    sorted_restock = sort_restock_items(filtered)
    enriched_restock = [
        {
            **it,
            "demand_class": fc_by_sku.get(str(it["sku_id"]), {}).get("demand_class"),
            "qty_56": fc_by_sku.get(str(it["sku_id"]), {}).get("qty_56"),
            "max_weekly_qty_8w": fc_by_sku.get(str(it["sku_id"]), {}).get("max_weekly_qty_8w"),
        }
        for it in sorted_restock
    ]

    xlsx_bytes = build_restock_forecast_excel(
        restock_items=enriched_restock,
        forecast_items=all_fc_rows,
        origin_date=snap_origin,
        model_version=model_version,
    )
    return {
        "filename": f"sunmart_restock_{snap_origin}.xlsx",
        "content": xlsx_bytes,
        "origin_date": str(snap_origin),
        "model_version": model_version,
        "is_mock_forecast": is_mock_forecast,
        "is_mock_stock": is_mock_stock,
        "counts": counts,
        "restock_rows": len(enriched_restock),
        "forecast_rows": len(all_fc_rows),
    }
