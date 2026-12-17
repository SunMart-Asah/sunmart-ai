"""Telegram webhook endpoint router."""
from __future__ import annotations

import hmac
from typing import Any

from fastapi import APIRouter, Header, HTTPException, Request, status

from sunmart_api.config import telegram_webhook_secret
from sunmart_api.schemas.common import ApiResponse, ok_response
from sunmart_channels.telegram.bot import handle_telegram_update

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

    outcome = handle_telegram_update(update, cfg=request.app.state.cfg, send_reply=True)
    return ok_response(outcome, message="Update Telegram diproses")
