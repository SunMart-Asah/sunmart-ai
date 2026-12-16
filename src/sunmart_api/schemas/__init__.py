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
    "RestockInputItem",
    "RestockParams",
    "RestockParamsUsed",
    "RestockRequest",
    "RestockOutputItem",
    "RestockResponse",
]
