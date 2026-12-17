"""Server API key authentication guard for sunmart_api."""
from __future__ import annotations

import hmac

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from sunmart_api.config import api_key_setting

_API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(api_key: str | None = Security(_API_KEY_HEADER)) -> str:
    """Validate X-API-Key header against SUNMART_API_KEY env var in constant time."""
    expected = api_key_setting()
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="SUNMART_API_KEY belum dikonfigurasi di server",
        )
    if not api_key or not hmac.compare_digest(api_key.strip(), expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key tidak valid atau kosong",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    return api_key
