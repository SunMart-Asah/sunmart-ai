"""Restock recommendation endpoint router."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from sunmart_api.services.restock import run_restock
from sunmart_api.schemas.api import RestockRequest, RestockResponse

router = APIRouter(tags=["restock"])


@router.post("/restock", response_model=RestockResponse)
def post_restock(body: RestockRequest, request: Request) -> RestockResponse:
    """Hitung prioritas dan usulan beli restock deterministik dalam satuan terkecil."""
    try:
        result = run_restock(
            items=[item.model_dump() for item in body.items],
            forecast_meta=body.forecast_meta.model_dump(),
            cfg=request.app.state.cfg,
            req_params=body.params.model_dump() if body.params else None,
            as_of_date=body.as_of_date,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return RestockResponse(**result)
