"""Facade combining domain-split Sun Mart agent tools and dispatchers."""
from __future__ import annotations

from typing import Any

import httpx

from sunmart_agent.tools.common import MAX_TOOL_ITEMS, STATUS_PRIORITY
from sunmart_agent.tools.export import EXPORT_DECLARATION, export_restock_excel
from sunmart_agent.tools.forecast import (
    FORECAST_DECLARATION,
    FORECAST_SYNC_DECLARATION,
    get_demand_forecast,
    trigger_forecast_sync,
)
from sunmart_agent.tools.knowledge import KNOWLEDGE_DECLARATION, search_knowledge
from sunmart_agent.tools.products import PRODUCTS_DECLARATION, get_products
from sunmart_agent.tools.restock import RESTOCK_DECLARATION, get_restock_recommendation
from sunmart_agent.tools.schedule import SCHEDULE_DECLARATION, manage_forecast_schedule
from sunmart_agent.tools.telegram_users import TELEGRAM_USERS_DECLARATION, manage_telegram_users

TOOL_DECLARATIONS: list[dict[str, Any]] = [
    PRODUCTS_DECLARATION,
    FORECAST_DECLARATION,
    RESTOCK_DECLARATION,
    KNOWLEDGE_DECLARATION,
    EXPORT_DECLARATION,
]

ADMIN_TOOL_DECLARATIONS: list[dict[str, Any]] = [
    *TOOL_DECLARATIONS,
    FORECAST_SYNC_DECLARATION,
    SCHEDULE_DECLARATION,
    TELEGRAM_USERS_DECLARATION,
]


def execute_tool(
    name: str,
    args: dict[str, Any] | None = None,
    cfg: dict[str, Any] | None = None,
    client: httpx.Client | None = None,
    is_admin: bool = False,
    model_bundle: dict[str, Any] | None = None,
    actor_id: str | None = None,
    channel: str = "web",
) -> dict[str, Any]:
    """Dispatch Gemini functionCall name to read-only or admin-authorized tools."""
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
    if name == "export_restock_excel":
        return export_restock_excel(
            origin_date=params.get("origin_date"),
            status_filter=str(params.get("status_filter", "semua")),
            channel=channel,
            actor_id=actor_id,
            cfg=cfg,
            client=client,
        )
    if name == "trigger_forecast_sync":
        if not is_admin:
            return {"error": "Akses ditolak: hanya admin Telegram terdaftar yang dapat menjalankan forecast."}
        return trigger_forecast_sync(
            as_of_date=params.get("as_of_date"),
            cfg=cfg,
            model_bundle=model_bundle,
            client=client,
        )
    if name == "manage_forecast_schedule":
        if not is_admin:
            return {"error": "Akses ditolak: hanya admin Telegram terdaftar yang dapat mengelola jadwal forecast."}
        return manage_forecast_schedule(
            action=str(params.get("action", "get")),
            enabled=params.get("enabled"),
            frequency=params.get("frequency"),
            day_of_week=params.get("day_of_week"),
            hour=params.get("hour"),
            minute=params.get("minute"),
        )
    if name == "manage_telegram_users":
        if not is_admin:
            return {"error": "Akses ditolak: hanya admin Telegram terdaftar yang dapat mengelola user Telegram."}
        return manage_telegram_users(
            action=str(params.get("action", "list")),
            chat_id=params.get("chat_id"),
            role=params.get("role"),
            label=params.get("label"),
            actor_chat_id=actor_id,
            client=client,
        )
    return {"error": f"Tool tidak dikenal: {name}"}


__all__ = [
    "ADMIN_TOOL_DECLARATIONS",
    "MAX_TOOL_ITEMS",
    "STATUS_PRIORITY",
    "TOOL_DECLARATIONS",
    "execute_tool",
    "export_restock_excel",
    "get_demand_forecast",
    "get_products",
    "get_restock_recommendation",
    "manage_forecast_schedule",
    "manage_telegram_users",
    "search_knowledge",
    "trigger_forecast_sync",
]
