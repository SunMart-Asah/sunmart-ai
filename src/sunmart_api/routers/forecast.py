"""Forecast endpoint router."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from sunmart_api.services.forecast import run_forecast
from sunmart_api.schemas.api import ForecastRequest, ForecastResponse

router = APIRouter(tags=["forecast"])


@router.post("/forecast", response_model=ForecastResponse)
def post_forecast(body: ForecastRequest, request: Request) -> ForecastResponse:
    """Hitung perkiraan permintaan 7 hari per SKU dari riwayat penjualan 56 hari."""
    try:
        result = run_forecast(
            as_of_date=body.as_of_date,
            start_date=body.start_date,
            sales=[s.model_dump() for s in body.sales],
            cfg=request.app.state.cfg,
            model_bundle=request.app.state.model_bundle,
            sku_ids=body.sku_ids,
            history_days=body.history_days,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ForecastResponse(**result)
