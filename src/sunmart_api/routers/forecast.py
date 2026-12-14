"""Forecast endpoint router (POST compute + save, GET read from Supabase)."""
from __future__ import annotations

from datetime import date
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from sunmart_api.auth import require_api_key
from sunmart_api.schemas.api import ForecastListResponse, ForecastRequest, ForecastResponse
from sunmart_api.services.forecast import run_forecast
from sunmart_api.services.forecast_store import (
    SupabaseConfigError,
    fetch_forecasts,
    save_forecast_snapshot,
)

router = APIRouter(tags=["forecast"], dependencies=[Depends(require_api_key)])


@router.post("/forecast", response_model=ForecastResponse)
def post_forecast(body: ForecastRequest, request: Request) -> ForecastResponse:
    """Hitung perkiraan permintaan 7 hari per SKU lalu simpan snapshot ke Supabase."""
    try:
        result = run_forecast(
            as_of_date=body.as_of_date,
            start_date=body.start_date,
            sales=[s.model_dump() for s in body.sales],
            cfg=request.app.state.cfg,
            model_bundle=request.app.state.model_bundle,
            products=[p.model_dump() for p in body.products] if body.products else None,
            history_days=body.history_days,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        saved = save_forecast_snapshot(result, body.as_of_date)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return ForecastResponse(**result, saved_to_store=saved)


@router.get("/forecast", response_model=ForecastListResponse)
def get_forecast(
    origin_date: date | None = None,
    sku_id: str | None = None,
    q: str | None = Query(default=None, description="Cari sku_id atau item_name"),
    tier: Literal["A", "B", "C"] | None = None,
    status: Literal["ok", "tidak_menentu", "riwayat_kurang", "tidak_laku_30_hari"] | None = None,
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> ForecastListResponse:
    """Ambil hasil forecast tersimpan dari Supabase (default origin_date terbaru)."""
    try:
        data = fetch_forecasts(
            origin_date=origin_date,
            sku_id=sku_id,
            q=q,
            tier=tier,
            status=status,
            limit=limit,
            offset=offset,
        )
    except SupabaseConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return ForecastListResponse(**data)
