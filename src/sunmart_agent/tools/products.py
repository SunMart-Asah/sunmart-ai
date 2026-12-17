"""Product and current stock lookup tool for Sun Mart AI agent."""
from __future__ import annotations

from typing import Any

import httpx

from sunmart_agent.tools.common import backend_settings, clamp_limit, fetch_backend_stock_page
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
            "query": {"type": "STRING", "description": "Cari substring nama barang atau sku_id."},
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
    """Read product stock status from Full-Stack backend or temporary synthetic mock."""
    safe_limit = clamp_limit(limit)
    base_url, token = backend_settings()
    if not base_url:
        return query_mock_products(query=query, category=category, stock_status=stock_status, limit=safe_limit)

    try:
        page_data = fetch_backend_stock_page(
            base_url=base_url,
            token=token,
            query=query,
            category=category,
            stock_status=stock_status,
            page=1,
            size=safe_limit,
            client=client,
        )
        items = page_data.get("items", [])
        return {
            "is_mock": False,
            "total_matching": int(page_data.get("total", len(items))),
            "items": [
                {
                    "sku_id": str(it.get("sku") or it.get("sku_id", "")),
                    "name": it.get("name") or it.get("item_name"),
                    "category": it.get("category"),
                    "current_stock": float(it.get("current_stock", 0.0)),
                    "min_stock": it.get("min_stock"),
                    "status": it.get("status"),
                }
                for it in items[:safe_limit]
            ],
        }
    except httpx.HTTPError:
        return {"is_mock": False, "error": "Gagal mengakses data stok dari layanan inventaris saat ini.", "items": []}
