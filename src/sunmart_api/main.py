"""FastAPI entrypoint for Sun Mart forecasting and restock API."""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from sunmart_api.services.forecast import load_config, load_runtime_model
from sunmart_api.routers.forecast import router as forecast_router
from sunmart_api.routers.restock import router as restock_router
from sunmart_api.schemas.api import HealthResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    app.state.cfg = cfg
    app.state.model_bundle = load_runtime_model(cfg)
    yield


app = FastAPI(
    title="Sun Mart AI API",
    version="0.1.0",
    description="API stateless untuk perkiraan permintaan 7 hari per SKU dan rekomendasi restock.",
    lifespan=lifespan,
)

app.include_router(forecast_router)
app.include_router(restock_router)


@app.get("/health", response_model=HealthResponse, tags=["health"])
def get_health(request: Request) -> HealthResponse:
    """Periksa kesiapan layanan API dan versi model yang termuat."""
    bundle = request.app.state.model_bundle
    return HealthResponse(
        status="ok",
        model_version=bundle["model_version"],
        last_train_origin=bundle.get("last_train_origin"),
    )
