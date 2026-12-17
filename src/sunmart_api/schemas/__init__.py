"""Domain-split Pydantic schemas for sunmart_api."""
from sunmart_api.schemas.agent import (
    ChatHistoryItem,
    ChatHistoryResponse,
    ChatRequest,
    ChatResponse,
)
from sunmart_api.schemas.common import ApiResponse, ok_response
from sunmart_api.schemas.forecast import (
    ForecastItem,
    ForecastListResponse,
    ForecastQueryParams,
    ForecastRequest,
    ForecastResponse,
    ForecastScheduleResponse,
    ForecastSyncCriticalItem,
    ForecastSyncRequest,
    ForecastSyncResponse,
    ProductMeta,
    SaleRecord,
)
from sunmart_api.schemas.health import HealthResponse
from sunmart_api.schemas.restock import (
    RestockInputItem,
    RestockOutputItem,
    RestockParams,
    RestockParamsUsed,
    RestockRequest,
    RestockResponse,
)
from sunmart_api.schemas.telegram import (
    TelegramUserDeleteResponse,
    TelegramUserItem,
    TelegramUserListResponse,
    TelegramUserUpsertRequest,
)

__all__ = [
    "ApiResponse",
    "ok_response",
    "ChatHistoryItem",
    "ChatHistoryResponse",
    "ChatRequest",
    "ChatResponse",
    "HealthResponse",
    "ProductMeta",
    "SaleRecord",
    "ForecastRequest",
    "ForecastQueryParams",
    "ForecastItem",
    "ForecastResponse",
    "ForecastListResponse",
    "ForecastSyncRequest",
    "ForecastSyncCriticalItem",
    "ForecastSyncResponse",
    "ForecastScheduleResponse",
    "RestockInputItem",
    "RestockParams",
    "RestockParamsUsed",
    "RestockRequest",
    "RestockOutputItem",
    "RestockResponse",
    "TelegramUserUpsertRequest",
    "TelegramUserItem",
    "TelegramUserListResponse",
    "TelegramUserDeleteResponse",
]
