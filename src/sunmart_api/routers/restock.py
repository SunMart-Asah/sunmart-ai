"""Restock recommendation endpoint router."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request

from sunmart_api.auth import require_api_key
from sunmart_api.schemas.common import ApiResponse, ok_response
from sunmart_api.schemas.restock import RestockRequest, RestockResponse
from sunmart_api.services.restock import run_restock

router = APIRouter(tags=["restock"], dependencies=[Depends(require_api_key)])


@router.post("/restock", response_model=ApiResponse[RestockResponse])
def post_restock(body: RestockRequest, request: Request) -> ApiResponse[RestockResponse]:
    """Hitung prioritas dan usulan beli restock deterministik dalam satuan terkecil."""
    try:
        result = run_restock(
            items=[item.model_dump() for item in body.items],
            origin_date=body.origin_date,
            cfg=request.app.state.cfg,
            req_params=body.params.model_dump() if body.params else None,
            as_of_date=body.as_of_date,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ok_response(RestockResponse(**result), message="Rekomendasi restock berhasil dihitung")
