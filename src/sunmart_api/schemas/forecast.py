"""Forecast schemas for POST /forecast and GET /forecast."""
from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field


class ProductMeta(BaseModel):
    sku_id: str = Field(..., min_length=1)
    item_name: str | None = None
    category: str | None = None


class SaleRecord(BaseModel):
    sku_id: str = Field(..., min_length=1)
    date: date
    qty: float = Field(..., ge=0.0)


class ForecastRequest(BaseModel):
    as_of_date: date
    start_date: date
    history_days: int | None = Field(default=None, ge=0)
    products: list[ProductMeta] | None = None
    sales: list[SaleRecord] = Field(default_factory=list)


class ForecastQueryParams(BaseModel):
    origin_date: date | None = None
    sku_id: str | None = None
    q: str | None = Field(default=None, description="Cari sku_id atau item_name")
    tier: Literal["A", "B", "C"] | None = None
    status: Literal["ok", "tidak_menentu", "riwayat_kurang", "tidak_laku_30_hari"] | None = None
    limit: int = Field(default=100, ge=1, le=1000)
    offset: int = Field(default=0, ge=0)


class ForecastItem(BaseModel):
    sku_id: str
    item_name: str | None = None
    category: str | None = None
    tier: Literal["A", "B", "C"]
    demand_class: str
    forecast_7d: float | None
    status: Literal["ok", "tidak_menentu", "riwayat_kurang", "tidak_laku_30_hari"]
    sold_days_56: int
    qty_56: float
    max_weekly_qty_8w: float
    last_sale_date: date | None


class ForecastResponse(BaseModel):
    origin_date: date
    horizon_days: int
    model_version: str
    generated_at: datetime
    saved_to_store: bool = False
    items: list[ForecastItem]


class ForecastListResponse(BaseModel):
    origin_date: date | None
    horizon_days: int = 7
    model_version: str | None = None
    total: int
    items: list[ForecastItem]
