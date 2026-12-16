"""Agent chat and conversation history router (Web channel)."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from sunmart_agent.orchestrator import ask_agent
from sunmart_api.auth import require_api_key
from sunmart_api.schemas.agent import ChatHistoryResponse, ChatRequest, ChatResponse
from sunmart_api.schemas.common import ApiResponse, ok_response
from sunmart_api.services.chat_store import (
    ChannelType,
    clear_chat_history,
    fetch_chat_history,
    save_chat_exchange,
)
from sunmart_api.services.supabase_client import SupabaseConfigError

router = APIRouter(tags=["agent"], dependencies=[Depends(require_api_key)])


@router.post("/chat", response_model=ApiResponse[ChatResponse])
def post_chat(body: ChatRequest, request: Request) -> ApiResponse[ChatResponse]:
    """Kirim pertanyaan ke asisten AI Sun Mart (opsional menyimpan riwayat via session_id)."""
    history: list[dict[str, str]] = []
    if body.session_id:
        try:
            history = fetch_chat_history("web", body.session_id, limit=8, strict=False)
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    result = ask_agent(body.message, history=history, cfg=request.app.state.cfg)

    if body.session_id:
        try:
            save_chat_exchange("web", body.session_id, body.message, result["reply"])
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    return ok_response(
        ChatResponse(
            reply=result["reply"],
            session_id=body.session_id,
            tools_used=result["tools_used"],
            fallback_used=result["fallback_used"],
        ),
        message="Respons asisten berhasil dibuat",
    )


@router.get("/chat/history", response_model=ApiResponse[ChatHistoryResponse])
def get_chat_history(
    session_id: str = Query(..., min_length=1, description="ID sesi web atau chat_id Telegram"),
    channel: ChannelType = Query(default="web", description="Saluran percakapan: web atau telegram"),
    limit: int = Query(default=50, ge=1, le=200),
) -> ApiResponse[ChatHistoryResponse]:
    """Ambil riwayat percakapan tersimpan dari Supabase."""
    try:
        items = fetch_chat_history(channel, session_id=session_id, limit=limit, strict=True)
    except SupabaseConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return ok_response(
        ChatHistoryResponse(session_id=session_id, items=items),
        message="Riwayat chat berhasil diambil",
    )


@router.delete("/chat/history", response_model=ApiResponse[dict[str, object]])
def delete_chat_history(
    session_id: str = Query(..., min_length=1, description="ID sesi web atau chat_id Telegram yang ingin direset"),
    channel: ChannelType = Query(default="web", description="Saluran percakapan: web atau telegram"),
) -> ApiResponse[dict[str, object]]:
    """Hapus riwayat percakapan untuk session_id dan channel tertentu."""
    try:
        clear_chat_history(channel, session_id=session_id, strict=True)
    except SupabaseConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return ok_response(
        {"session_id": session_id, "channel": channel, "cleared": True},
        message="Riwayat chat berhasil dihapus",
    )
