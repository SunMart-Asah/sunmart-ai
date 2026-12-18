"""Supabase REST repository for storing and reading forecast snapshots."""
from __future__ import annotations

import re
from datetime import date
from typing import Any

import httpx

from sunmart_api.services.supabase_client import (
    SupabaseConfigError,
    http_error_detail as _http_error_detail,
    is_supabase_configured,
    supabase_headers as _headers,
    supabase_settings as _supabase_settings,
)

BATCH_SIZE = 500


def _parse_total_from_range(content_range: str | None, fallback: int) -> int:
    if not content_range or "/" not in content_range:
        return fallback
    total_part = content_range.rsplit("/", 1)[-1].strip()
    return int(total_part) if total_part.isdigit() else fallback


def save_forecast_snapshot(
    result: dict[str, Any],
    as_of_date: date,
    client: httpx.Client | None = None,
) -> bool:
    """Upsert `public.forecasts` header and `public.forecast_items` rows. Returns False if unconfigured."""
    url, key = _supabase_settings()
    if not url or not key:
        return False

    items = result.get("items", [])
    if not items:
        return True

    forecasts_url = f"{url}/rest/v1/forecasts"
    items_url = f"{url}/rest/v1/forecast_items"
    header_payload = {
        "origin_date": str(result["origin_date"]),
        "as_of_date": str(as_of_date),
        "horizon_days": int(result["horizon_days"]),
        "model_version": result["model_version"],
        "generated_at": result["generated_at"].isoformat(),
    }

    owns_client = client is None
    http = client or httpx.Client(timeout=15.0)
    try:
        header_resp = http.post(
            forecasts_url,
            params={"on_conflict": "origin_date"},
            headers=_headers(key, {"Prefer": "resolution=merge-duplicates,return=representation"}),
            json=header_payload,
        )
        header_resp.raise_for_status()
        forecast_id = header_resp.json()[0]["id"]

        rows = [
            {
                "forecast_id": forecast_id,
                "sku_id": item["sku_id"],
                "item_name": item.get("item_name"),
                "category": item.get("category"),
                "tier": item["tier"],
                "demand_class": item["demand_class"],
                "status": item["status"],
                "forecast_7d": item["forecast_7d"],
                "sold_days_56": int(item["sold_days_56"]),
                "qty_56": float(item["qty_56"]),
                "max_weekly_qty_8w": float(item["max_weekly_qty_8w"]),
                "last_sale_date": str(item["last_sale_date"]) if item.get("last_sale_date") else None,
            }
            for item in items
        ]

        item_headers = _headers(key, {"Prefer": "resolution=merge-duplicates,return=minimal"})
        for i in range(0, len(rows), BATCH_SIZE):
            resp = http.post(
                items_url,
                params={"on_conflict": "forecast_id,sku_id"},
                headers=item_headers,
                json=rows[i : i + BATCH_SIZE],
            )
            resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Gagal menyimpan forecast ke Supabase: {_http_error_detail(exc)}") from exc
    finally:
        if owns_client:
            http.close()
    return True


_FORECAST_ORDER_MAP = {
    "terlaris": "tier.asc,forecast_7d.desc.nullslast,sku_id.asc",
    "terjarang": "tier.desc,sold_days_56.asc,qty_56.asc,forecast_7d.asc.nullsfirst,sku_id.asc",
}


def fetch_forecasts(
    origin_date: date | None = None,
    sku_id: str | None = None,
    q: str | None = None,
    tier: str | None = None,
    status: str | None = None,
    sort_by: str = "terlaris",
    limit: int = 100,
    offset: int = 0,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Read `public.forecasts` header + filtered `public.forecast_items` from Supabase."""
    url, key = _supabase_settings()
    if not url or not key:
        raise SupabaseConfigError("SUPABASE_URL dan SUPABASE_SERVICE_ROLE_KEY belum dikonfigurasi")

    forecasts_url = f"{url}/rest/v1/forecasts"
    items_url = f"{url}/rest/v1/forecast_items"
    owns_client = client is None
    http = client or httpx.Client(timeout=15.0)
    try:
        hdr_params: dict[str, str] = {
            "select": "id,origin_date,horizon_days,model_version",
            "limit": "1",
        }
        if origin_date is None:
            hdr_params["order"] = "origin_date.desc"
        else:
            hdr_params["origin_date"] = f"eq.{origin_date}"

        hdr_resp = http.get(forecasts_url, params=hdr_params, headers=_headers(key))
        hdr_resp.raise_for_status()
        hdr_rows = hdr_resp.json()
        if not hdr_rows:
            return {"origin_date": origin_date, "horizon_days": 7, "model_version": None, "total": 0, "items": []}
        header = hdr_rows[0]

        params: dict[str, str] = {
            "select": (
                "sku_id,item_name,category,tier,demand_class,status,"
                "forecast_7d,sold_days_56,qty_56,max_weekly_qty_8w,last_sale_date"
            ),
            "forecast_id": f"eq.{header['id']}",
            "order": _FORECAST_ORDER_MAP.get(sort_by, _FORECAST_ORDER_MAP["terlaris"]),
            "limit": str(limit),
            "offset": str(offset),
        }
        if sku_id:
            params["sku_id"] = f"eq.{sku_id}"
        if tier:
            params["tier"] = f"eq.{tier}"
        if status:
            params["status"] = f"eq.{status}"
        if q and q.strip():
            safe_q = re.sub(r"[(),*]", " ", q).strip()
            if safe_q:
                params["or"] = f"(sku_id.ilike.*{safe_q}*,item_name.ilike.*{safe_q}*)"

        resp = http.get(items_url, params=params, headers=_headers(key, {"Prefer": "count=exact"}))
        resp.raise_for_status()
        rows = resp.json()
        total = _parse_total_from_range(resp.headers.get("content-range"), len(rows))
        return {
            "origin_date": header["origin_date"],
            "horizon_days": header["horizon_days"],
            "model_version": header["model_version"],
            "total": total,
            "items": rows,
        }
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Gagal membaca forecast dari Supabase: {_http_error_detail(exc)}") from exc
    finally:
        if owns_client:
            http.close()


def fetch_all_forecast_items(
    origin_date: date | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Paginate through all forecast items (Tier A, B, C) for an origin_date."""
    page_size = 1000
    offset = 0
    all_items: list[dict[str, Any]] = []
    resolved_origin: date | None = origin_date
    model_version: str | None = None

    while True:
        res = fetch_forecasts(
            origin_date=resolved_origin,
            limit=page_size,
            offset=offset,
            client=client,
        )
        if res.get("origin_date") and resolved_origin is None:
            resolved_origin = date.fromisoformat(str(res["origin_date"]))
        if model_version is None and res.get("model_version"):
            model_version = res["model_version"]
        batch = res.get("items") or []
        all_items.extend(batch)
        total = int(res.get("total") or 0)
        if not batch or len(all_items) >= total or len(batch) < page_size:
            break
        offset += page_size

    return {
        "origin_date": resolved_origin,
        "model_version": model_version,
        "items": all_items,
    }
