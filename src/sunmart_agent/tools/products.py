"""Product and current stock lookup tool for Sun Mart AI agent."""
from __future__ import annotations

from typing import Any

import httpx

from sunmart_agent.tools.backend_client import fetch_all_products
from sunmart_agent.tools.common import backend_settings, clamp_limit
from sunmart_agent.tools.mock_inventory import query_mock_products

PRODUCTS_DECLARATION: dict[str, Any] = {
    "name": "get_products",
    "description": (
        "Ambil daftar produk dan stok terkini dari backend inventaris (atau mock sementara). "
        "Selalu gunakan filter query, category, atau stock_status agar hasilnya ringkas."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "query": {"type": "STRING", "description": "Cari substring nama barang, sku_id, atau barcode."},
            "category": {"type": "STRING", "description": "Filter kategori barang persis."},
            "stock_status": {
                "type": "STRING",
                "enum": ["minus", "menipis", "aman"],
                "description": "Filter status stok terkini.",
            },
            "limit": {"type": "INTEGER", "description": "Maksimal item yang dikembalikan (1-20)."},
        },
    },
}


def get_products(
    query: str | None = None,
    category: str | None = None,
    stock_status: str | None = None,
    limit: int = 15,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Read product stock status from Full-Stack `/ml/products` (with TTL cache) or mock."""
    safe_limit = clamp_limit(limit)
    base_url, _ = backend_settings()
    if not base_url:
        return query_mock_products(query=query, category=category, stock_status=stock_status, limit=safe_limit)

    try:
        rows = fetch_all_products(client=client)
    except httpx.HTTPError:
        return {"is_mock": False, "error": "Gagal mengakses data stok dari layanan inventaris saat ini.", "items": []}

    if query and query.strip():
        needle = query.strip().lower()
        rows = [
            r for r in rows
            if needle in r["sku_id"].lower()
            or needle in r["barcode"].lower()
            or needle in (r.get("name") or "").lower()
        ]
    if category and category.strip():
        cat = category.strip().lower()
        rows = [r for r in rows if (r.get("category") or "").lower() == cat]
    if stock_status and stock_status.strip():
        st = stock_status.strip().lower()
        rows = [r for r in rows if (r.get("status") or "").lower() == st]

    return {
        "is_mock": False,
        "total_matching": len(rows),
        "items": rows[:safe_limit],
    }
