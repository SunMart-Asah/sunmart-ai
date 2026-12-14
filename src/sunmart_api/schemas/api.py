"""Pydantic schemas for Sun Mart forecasting and restock API."""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    model_version: str
    last_train_origin: str | None = None
    supabase_configured: bool = False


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
    products: list[ProductMeta] | None = None
    sales: list[SaleRecord] = Field(default_factory=list)
    history_days: int | None = Field(default=None, ge=0)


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


class ForecastMeta(BaseModel):
    model_version: str
    origin_date: date


class RestockParams(BaseModel):
    safety_mode: Literal["service_level", "percent"] | None = None
    service_level: float | None = None
    safety_percent: float | None = Field(default=None, ge=0.0)
    lead_time_days: int | None = Field(default=None, ge=0)
    review_period_days: int | None = Field(default=None, ge=1)


class RestockRequest(BaseModel):
    items: list[RestockInputItem]
    forecast_meta: ForecastMeta
    params: RestockParams | None = None
    as_of_date: date | None = None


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
    flags: list[str]
    reason_codes: list[str]


class RestockResponse(BaseModel):
    items: list[RestockOutputItem]
    params_used: dict[str, Any]
    model_version: str
    origin_date: date
