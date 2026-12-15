"""Standard API response envelope."""
from __future__ import annotations

from typing import Generic, TypeVar

from pydantic import BaseModel

T = TypeVar("T")


class ApiResponse(BaseModel, Generic[T]):
    code: int
    success: bool
    message: str
    data: T | None = None


def ok_response(data: T, message: str, code: int = 200) -> ApiResponse[T]:
    """Build a uniform success response envelope."""
    return ApiResponse(code=code, success=True, message=message, data=data)
