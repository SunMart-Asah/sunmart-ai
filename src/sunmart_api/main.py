"""FastAPI entrypoint for Sun Mart forecasting and restock API."""
from __future__ import annotations

from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request

from sunmart_api.routers.forecast import router as forecast_router
from sunmart_api.routers.restock import router as restock_router
from sunmart_api.schemas.health import HealthResponse
from sunmart_api.services.forecast import REPO_ROOT, load_config, load_runtime_model
from sunmart_api.services.forecast_store import is_supabase_configured


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv(REPO_ROOT / ".env")
    cfg = load_config()
    app.state.cfg = cfg
    app.state.model_bundle = load_runtime_model(cfg)
    yield


app = FastAPI(
    title="Sun Mart AI API",
    version="0.1.0",
    description="API untuk perkiraan permintaan 7 hari per SKU (simpan ke Supabase) dan rekomendasi restock.",
    lifespan=lifespan,
)

app.include_router(forecast_router)
app.include_router(restock_router)


@app.get("/health", response_model=HealthResponse, tags=["health"])
def get_health(request: Request) -> HealthResponse:
    """Periksa kesiapan layanan API, versi model, dan konfigurasi Supabase."""
    bundle = request.app.state.model_bundle
    return HealthResponse(
        status="ok",
        model_version=bundle["model_version"],
        last_train_origin=bundle.get("last_train_origin"),
        supabase_configured=is_supabase_configured(),
    )
