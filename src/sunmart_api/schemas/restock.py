"""Restock schemas for POST /restock."""
from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class RestockInputItem(BaseModel):
    sku_id: str = Field(..., min_length=1)
    item_name: str | None = None
    category: str | None = None
    forecast_7d: float | None = Field(default=None, ge=0.0)
    tier: Literal["A", "B", "C"]
    current_stock: float
    stock_reliability: str = "Terverifikasi"
    demand_class: str | None = None
    qty_56: float | None = Field(default=None, ge=0.0)
    max_weekly_qty_8w: float | None = Field(default=None, ge=0.0)
    status: str | None = None


class RestockParams(BaseModel):
    safety_mode: Literal["service_level", "percent"] | None = None
    service_level: float | None = None
    safety_percent: float | None = Field(default=None, ge=0.0)
    lead_time_days: int | None = Field(default=None, ge=0)
    review_period_days: int | None = Field(default=None, ge=1)


class RestockParamsUsed(BaseModel):
    safety_mode: Literal["service_level", "percent"]
    service_level: float
    safety_percent: float
    lead_time_days: int
    lead_time_is_assumption: bool
    review_period_days: int
    coverage_days: int
    stale_forecast_days: int


class RestockRequest(BaseModel):
    origin_date: date | None = None
    as_of_date: date | None = None
    params: RestockParams | None = None
    items: list[RestockInputItem]


class RestockOutputItem(BaseModel):
    sku_id: str
    item_name: str | None = None
    category: str | None = None
    tier: Literal["A", "B", "C"]
    current_stock: float
    forecast_7d: float | None
    daily_rate: float | None
    days_left: float | None
    safety_stock: float | None
    target_stock: float | None
    reorder_point: float | None
    suggested_order: int
    status: Literal["Kritis", "Segera restock", "Aman", "Cek manual"]
    summary: str
    flags: list[str]


class RestockResponse(BaseModel):
    origin_date: date | None = None
    is_forecast_outdated: bool = False
    warning: str | None = None
    items: list[RestockOutputItem]
    params_used: RestockParamsUsed
