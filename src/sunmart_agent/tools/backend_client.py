"""HTTP client and short-lived in-memory TTL cache for Full-Stack backend `/ml/*` APIs."""
from __future__ import annotations

import threading
import time
from typing import Any

import httpx

from sunmart_api.config import backend_settings

PRODUCTS_CACHE_TTL_SECONDS = 60.0

_CACHE_LOCK = threading.Lock()
_PRODUCTS_CACHE: dict[tuple[str, str], tuple[float, list[dict[str, Any]]]] = {}


def clear_products_cache() -> None:
    """Clear cached `/ml/products` snapshots (useful in tests or forced refresh)."""
    with _CACHE_LOCK:
        _PRODUCTS_CACHE.clear()


def compute_stock_status(current_stock: float, min_stock: float) -> str:
    """Compute inventory status label consistent with Sun Mart rules."""
    if current_stock < 0:
        return "minus"
    if current_stock <= min_stock:
        return "menipis"
    return "aman"


def _normalize_product_row(raw: dict[str, Any]) -> dict[str, Any]:
    cur = float(raw.get("current_stock", 0.0))
    min_st = float(raw.get("min_stock") or 0.0)
    status = raw.get("status") or compute_stock_status(cur, min_st)
    return {
        "product_id": raw.get("product_id"),
        "sku_id": str(raw.get("sku") or raw.get("sku_id", "")).strip(),
        "barcode": str(raw.get("barcode") or "").strip(),
        "name": raw.get("name") or raw.get("item_name"),
        "category": raw.get("category"),
        "price": raw.get("price"),
        "current_stock": cur,
        "min_stock": min_st,
        "status": status,
    }


def backend_headers(token: str) -> dict[str, str]:
    """Build X-API-Key auth header for Full-Stack `/api/ml/*` endpoints."""
    return {"X-API-Key": token} if token else {}


def fetch_all_products(
    client: httpx.Client | None = None,
    ttl_seconds: float = PRODUCTS_CACHE_TTL_SECONDS,
    force_refresh: bool = False,
) -> list[dict[str, Any]]:
    """Fetch all active products from `GET {base_url}/ml/products` with in-memory TTL caching."""
    base_url, token = backend_settings()
    if not base_url:
        return []

    cache_key = (base_url, token)
    now = time.monotonic()
    if not force_refresh and ttl_seconds > 0:
        with _CACHE_LOCK:
            cached = _PRODUCTS_CACHE.get(cache_key)
            if cached and (now - cached[0]) < ttl_seconds:
                return list(cached[1])

    owns_client = client is None
    http = client or httpx.Client(timeout=25.0)
    try:
        resp = http.get(f"{base_url}/ml/products", headers=backend_headers(token))
        resp.raise_for_status()
        raw_items = resp.json().get("items", [])
    finally:
        if owns_client:
            http.close()

    normalized = [_normalize_product_row(it) for it in raw_items]
    if ttl_seconds > 0:
        with _CACHE_LOCK:
            _PRODUCTS_CACHE[cache_key] = (time.monotonic(), normalized)
    return list(normalized)
