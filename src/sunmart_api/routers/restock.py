"""Restock recommendation and Excel export endpoints."""
from __future__ import annotations

from datetime import date
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import Response

from sunmart_api.auth import require_api_key
from sunmart_api.schemas.common import ApiResponse, ok_response
from sunmart_api.schemas.restock import RestockRequest, RestockResponse
from sunmart_api.services.excel_export import generate_restock_export
from sunmart_api.services.restock import run_restock

router = APIRouter(tags=["restock"], dependencies=[Depends(require_api_key)])
_XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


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


@router.get("/restock/export")
def export_restock_excel_endpoint(
    request: Request,
    origin_date: date | None = Query(default=None, description="Tanggal snapshot forecast YYYY-MM-DD (default terbaru)"),
    status_filter: Literal["semua", "prioritas", "Kritis", "Segera restock", "Cek manual", "Aman"] = Query(
        default="semua",
        description="Filter baris sheet Restock Prioritas ('semua' atau 'prioritas' / status tertentu)",
    ),
) -> Response:
    """Unduh laporan Excel (.xlsx) 2 sheet berisi Restock Prioritas & Forecast 7 Hari lengkap."""
    try:
        out = generate_restock_export(
            origin_date=origin_date,
            status_filter=status_filter,
            cfg=request.app.state.cfg,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return Response(
        content=out["content"],
        media_type=_XLSX_MIME,
        headers={"Content-Disposition": f'attachment; filename="{out["filename"]}"'},
    )
