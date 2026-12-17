"""Telegram webhook and admin user-management endpoints."""
from __future__ import annotations

import hmac
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Header, Request, status

from sunmart_api.auth import require_api_key
from sunmart_api.config import (
    telegram_admin_chat_ids,
    telegram_allowed_chat_ids,
    telegram_bot_token,
    telegram_webhook_secret,
)
from sunmart_api.schemas.common import ApiResponse, ok_response
from sunmart_api.schemas.telegram import (
    TelegramUserDeleteResponse,
    TelegramUserItem,
    TelegramUserListResponse,
    TelegramUserUpsertRequest,
)
from sunmart_api.services.supabase_client import SupabaseConfigError
from sunmart_api.services.telegram_user_store import (
    delete_telegram_user,
    list_telegram_users,
    upsert_telegram_user,
)
from sunmart_channels.telegram.bot import handle_telegram_update, sync_telegram_commands

router = APIRouter(tags=["telegram"])


@router.post("/telegram/webhook", response_model=ApiResponse[dict[str, Any]])
def telegram_webhook(
    update: dict[str, Any],
    request: Request,
    secret_token: str | None = Header(default=None, alias="X-Telegram-Bot-Api-Secret-Token"),
) -> ApiResponse[dict[str, Any]]:
    """Receive Telegram Bot API webhook updates secured by secret token."""
    expected = telegram_webhook_secret()
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="TELEGRAM_WEBHOOK_SECRET belum dikonfigurasi di server",
        )
    if not secret_token or not hmac.compare_digest(secret_token.strip(), expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Secret token webhook Telegram tidak valid",
        )

    outcome = handle_telegram_update(
        update,
        cfg=request.app.state.cfg,
        model_bundle=getattr(request.app.state, "model_bundle", None),
        send_reply=True,
    )
    return ok_response(outcome, message="Update Telegram diproses")


@router.get(
    "/telegram/users",
    response_model=ApiResponse[TelegramUserListResponse],
    dependencies=[Depends(require_api_key)],
)
def get_telegram_users() -> ApiResponse[TelegramUserListResponse]:
    """Daftar seluruh chat_id Telegram terdaftar beserta perannya (.env + Supabase)."""
    try:
        data = list_telegram_users(strict=True)
    except SupabaseConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return ok_response(TelegramUserListResponse(**data), message="Daftar user Telegram berhasil diambil")


@router.post(
    "/telegram/users",
    response_model=ApiResponse[TelegramUserItem],
    dependencies=[Depends(require_api_key)],
)
def upsert_telegram_user_endpoint(body: TelegramUserUpsertRequest) -> ApiResponse[TelegramUserItem]:
    """Tambah atau perbarui peran chat_id Telegram ('admin' atau 'user') di Supabase."""
    try:
        saved = upsert_telegram_user(body.chat_id, body.role, label=body.label, added_by="web_api")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except SupabaseConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    if telegram_bot_token():
        sync_telegram_commands()

    env_ids = telegram_allowed_chat_ids() | telegram_admin_chat_ids()
    source = "env+db" if saved["chat_id"] in env_ids else "db"
    return ok_response(
        TelegramUserItem(**saved, source=source),
        message="User Telegram berhasil disimpan",
    )


@router.delete(
    "/telegram/users/{chat_id}",
    response_model=ApiResponse[TelegramUserDeleteResponse],
    dependencies=[Depends(require_api_key)],
)
def delete_telegram_user_endpoint(chat_id: str) -> ApiResponse[TelegramUserDeleteResponse]:
    """Hapus akses chat_id Telegram yang tersimpan di Supabase."""
    try:
        deleted = delete_telegram_user(chat_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except SupabaseConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    if not deleted:
        raise HTTPException(status_code=404, detail=f"chat_id {chat_id} tidak ditemukan di database")

    if telegram_bot_token():
        sync_telegram_commands()

    return ok_response(
        TelegramUserDeleteResponse(chat_id=chat_id, deleted=True),
        message="Akses user Telegram berhasil dihapus",
    )
