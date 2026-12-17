"""Facade combining domain-split Sun Mart agent tools and dispatchers."""
from __future__ import annotations

from typing import Any

import httpx

from sunmart_agent.tools.common import MAX_TOOL_ITEMS, STATUS_PRIORITY
from sunmart_agent.tools.forecast import FORECAST_DECLARATION, get_demand_forecast
from sunmart_agent.tools.knowledge import KNOWLEDGE_DECLARATION, search_knowledge
from sunmart_agent.tools.products import PRODUCTS_DECLARATION, get_products
from sunmart_agent.tools.restock import RESTOCK_DECLARATION, get_restock_recommendation

TOOL_DECLARATIONS: list[dict[str, Any]] = [
    PRODUCTS_DECLARATION,
    FORECAST_DECLARATION,
    RESTOCK_DECLARATION,
    KNOWLEDGE_DECLARATION,
]


def execute_tool(
    name: str,
    args: dict[str, Any] | None = None,
    cfg: dict[str, Any] | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Dispatch Gemini functionCall name to the matching read-only tool."""
    params = args or {}
    if name == "get_products":
        return get_products(
            query=params.get("query"),
            category=params.get("category"),
            stock_status=params.get("stock_status"),
            limit=params.get("limit", 15),
            client=client,
        )
    if name == "get_demand_forecast":
        return get_demand_forecast(
            query=params.get("query"),
            sku_id=params.get("sku_id"),
            tier=params.get("tier"),
            status=params.get("status"),
            origin_date=params.get("origin_date"),
            sort_by=params.get("sort_by", "terlaris"),
            offset=params.get("offset", 0),
            limit=params.get("limit", 15),
            client=client,
        )
    if name == "get_restock_recommendation":
        return get_restock_recommendation(
            query=params.get("query"),
            status_filter=params.get("status_filter", "prioritas"),
            only_unreliable=bool(params.get("only_unreliable", False)),
            origin_date=params.get("origin_date"),
            safety_mode=params.get("safety_mode"),
            service_level=params.get("service_level"),
            safety_percent=params.get("safety_percent"),
            lead_time_days=params.get("lead_time_days"),
            review_period_days=params.get("review_period_days"),
            limit=params.get("limit", 15),
            cfg=cfg,
            client=client,
        )
    if name == "search_knowledge":
        return search_knowledge(
            query=str(params.get("query", "")),
            top_k=params.get("top_k", 4),
            client=client,
        )
    return {"error": f"Tool tidak dikenal: {name}"}


__all__ = [
    "MAX_TOOL_ITEMS",
    "STATUS_PRIORITY",
    "TOOL_DECLARATIONS",
    "execute_tool",
    "get_demand_forecast",
    "get_products",
    "get_restock_recommendation",
    "search_knowledge",
]
