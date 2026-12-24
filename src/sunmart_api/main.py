"""FastAPI entrypoint for Sun Mart forecasting and restock API."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
import logging

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from sunmart_api.config import forecast_sync_enabled, telegram_bot_token
from sunmart_api.routers.agent import router as agent_router
from sunmart_api.routers.forecast import router as forecast_router
from sunmart_api.routers.restock import router as restock_router
from sunmart_api.routers.telegram import router as telegram_router
from sunmart_api.schemas.common import ApiResponse, ok_response
from sunmart_api.schemas.health import HealthResponse
from sunmart_api.services.forecast import REPO_ROOT, load_config, load_runtime_model
from sunmart_api.services.forecast_store import is_supabase_configured
from sunmart_api.services.scheduler import scheduler_loop
from sunmart_channels.telegram.bot import sync_telegram_commands


def _configure_app_logging() -> None:
    """Ensure `sunmart_api.*` INFO/WARNING/ERROR logs surface under uvicorn while preserving pytest capture."""
    app_logger = logging.getLogger("sunmart_api")
    if app_logger.level == logging.NOTSET:
        app_logger.setLevel(logging.INFO)
    if not app_logger.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s:     [%(name)s] %(message)s"))
        app_logger.addHandler(handler)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _configure_app_logging()
    load_dotenv(REPO_ROOT / ".env")
    cfg = load_config()
    app.state.cfg = cfg
    app.state.model_bundle = load_runtime_model(cfg)
    if telegram_bot_token():
        with suppress(Exception):
            await asyncio.to_thread(sync_telegram_commands)
    scheduler_task: asyncio.Task[None] | None = None
    if forecast_sync_enabled():
        scheduler_task = asyncio.create_task(scheduler_loop(app.state))
    app.state.scheduler_task = scheduler_task
    try:
        yield
    finally:
        if scheduler_task is not None:
            scheduler_task.cancel()
            with suppress(asyncio.CancelledError):
                await scheduler_task


app = FastAPI(
    title="Sun Mart AI API",
    version="0.1.0",
    description="API untuk perkiraan permintaan 7 hari per SKU (simpan ke Supabase) dan rekomendasi restock.",
    lifespan=lifespan,
)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"code": exc.status_code, "success": False, "message": str(exc.detail), "data": None},
        headers=exc.headers,
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    errors = [
        {
            "field": ".".join(str(part) for part in err.get("loc", ())),
            "message": err.get("msg", "Input tidak valid"),
        }
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={"code": 422, "success": False, "message": "Validasi input gagal", "data": errors},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content={"code": 500, "success": False, "message": "Terjadi kesalahan internal server", "data": None},
    )


app.include_router(forecast_router)
app.include_router(restock_router)
app.include_router(agent_router)
app.include_router(telegram_router)


@app.get("/health", response_model=ApiResponse[HealthResponse], tags=["health"])
def get_health(request: Request) -> ApiResponse[HealthResponse]:
    """Periksa kesiapan layanan API, versi model, dan konfigurasi Supabase."""
    bundle = request.app.state.model_bundle
    return ok_response(
        HealthResponse(
            status="ok",
            model_version=bundle["model_version"],
            last_train_origin=bundle.get("last_train_origin"),
            supabase_configured=is_supabase_configured(),
        ),
        message="Layanan API siap",
    )
