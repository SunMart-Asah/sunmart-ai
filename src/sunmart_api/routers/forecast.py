"""Forecast endpoint router (POST compute + save, GET read from Supabase)."""
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request

from sunmart_api.auth import require_api_key
from sunmart_api.schemas.common import ApiResponse, ok_response
from sunmart_api.schemas.forecast import (
    ForecastListResponse,
    ForecastQueryParams,
    ForecastRequest,
    ForecastResponse,
    ForecastScheduleResponse,
    ForecastSyncRequest,
    ForecastSyncResponse,
)
from sunmart_api.services.forecast import run_forecast
from sunmart_api.services.forecast_store import (
    SupabaseConfigError,
    fetch_forecasts,
    save_forecast_snapshot,
)
from sunmart_api.services.forecast_sync import sync_and_run_forecast
from sunmart_api.services.scheduler import get_schedule_status

router = APIRouter(tags=["forecast"], dependencies=[Depends(require_api_key)])


@router.post("/forecast", response_model=ApiResponse[ForecastResponse])
def post_forecast(body: ForecastRequest, request: Request) -> ApiResponse[ForecastResponse]:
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

    return ok_response(ForecastResponse(**result, saved_to_store=saved), message="Forecast berhasil dihitung")


@router.get("/forecast", response_model=ApiResponse[ForecastListResponse])
def get_forecast(params: Annotated[ForecastQueryParams, Query()]) -> ApiResponse[ForecastListResponse]:
    """Ambil hasil forecast tersimpan dari Supabase (default origin_date terbaru)."""
    try:
        data = fetch_forecasts(
            origin_date=params.origin_date,
            sku_id=params.sku_id,
            q=params.q,
            tier=params.tier,
            status=params.status,
            limit=params.limit,
            offset=params.offset,
        )
    except SupabaseConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return ok_response(ForecastListResponse(**data), message="Data forecast berhasil diambil")


@router.post("/forecast/sync", response_model=ApiResponse[ForecastSyncResponse])
def post_forecast_sync(
    request: Request,
    body: ForecastSyncRequest | None = Body(default=None),
) -> ApiResponse[ForecastSyncResponse]:
    """Tarik penjualan /ml/sales & produk /ml/products, hitung forecast 7 hari, dan simpan ke Supabase."""
    as_of_date = body.as_of_date if body else None
    try:
        summary = sync_and_run_forecast(
            as_of_date=as_of_date,
            cfg=request.app.state.cfg,
            model_bundle=request.app.state.model_bundle,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        status_code = 503 if "belum dikonfigurasi" in str(exc).lower() else 502
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc

    return ok_response(ForecastSyncResponse(**summary), message="Sinkronisasi dan forecast berhasil dijalankan")


@router.get("/forecast/schedule", response_model=ApiResponse[ForecastScheduleResponse])
def get_forecast_schedule() -> ApiResponse[ForecastScheduleResponse]:
    """Lihat konfigurasi jadwal auto-forecast aktif beserta status eksekusi terakhir."""
    return ok_response(
        ForecastScheduleResponse(**get_schedule_status()),
        message="Status jadwal auto-forecast berhasil diambil",
    )
