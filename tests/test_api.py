"""Synthetic tests for sunmart_api (uses zero confidential Sun Mart data)."""
from __future__ import annotations

import json
from datetime import date, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

from sunmart_api.main import app
from sunmart_api.services import forecast_store

TEST_API_KEY = "test-sunmart-key"


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("sunmart_api.main.load_dotenv", lambda *a, **kw: False)
    monkeypatch.setenv("SUNMART_API_KEY", TEST_API_KEY)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    with TestClient(app) as tc:
        tc.headers.update({"X-API-Key": TEST_API_KEY})
        yield tc


def _make_sales(sku_id: str, as_of: date, offsets_and_qty: list[tuple[int, float]]) -> list[dict]:
    return [
        {"sku_id": sku_id, "date": str(as_of - timedelta(days=offset)), "qty": qty}
        for offset, qty in offsets_and_qty
    ]


def _unwrap_ok(res, expected_code: int = 200) -> dict:
    assert res.status_code == expected_code
    env = res.json()
    assert env["code"] == expected_code
    assert env["success"] is True
    assert isinstance(env["message"], str) and env["message"]
    assert env["data"] is not None
    return env["data"]


def _assert_err(res, expected_code: int) -> dict:
    assert res.status_code == expected_code
    env = res.json()
    assert env["code"] == expected_code
    assert env["success"] is False
    assert isinstance(env["message"], str) and env["message"]
    assert "data" in env
    return env


def test_health(client: TestClient):
    data = _unwrap_ok(client.get("/health", headers={}))
    assert data["status"] == "ok"
    assert data["model_version"].startswith("xgboost_tweedie_")
    assert data["supabase_configured"] is False

    openapi = client.get("/openapi.json").json()
    get_params = {p["name"] for p in openapi["paths"]["/forecast"]["get"]["parameters"]}
    assert {"origin_date", "sku_id", "q", "tier", "status", "limit", "offset"} <= get_params
    assert "RestockParamsUsed" in openapi["components"]["schemas"]

    err_404 = _assert_err(client.get("/tidak-ada"), 404)
    assert err_404["data"] is None


def test_forecast_tiers_leading_zero_and_inactive(client: TestClient):
    as_of = date(2026, 11, 30)
    start = date(2026, 10, 6)
    sales = (
        # Tier A active smooth (leading zero sku_id)
        _make_sales("00123", as_of, [(d, 5.0) for d in range(50)])
        # Tier B (5 sold days in 56d)
        + _make_sales("00456", as_of, [(1, 4.0), (5, 3.0), (10, 5.0), (15, 2.0), (20, 6.0)])
        # Tier C (2 sold days)
        + _make_sales("00789", as_of, [(2, 1.0), (12, 2.0)])
        # Inactive >= 30 days (sold 10 days long ago: offsets 35..44)
        + _make_sales("00999", as_of, [(d, 3.0) for d in range(35, 45)])
    )
    body = _unwrap_ok(
        client.post(
            "/forecast",
            json={
                "as_of_date": str(as_of),
                "start_date": str(start),
                "products": [{"sku_id": s} for s in ["00123", "00456", "00789", "00999", "00000"]],
                "sales": sales,
            },
        )
    )
    assert body["origin_date"] == "2026-12-01"
    assert body["horizon_days"] == 7

    by_sku = {item["sku_id"]: item for item in body["items"]}
    assert by_sku["00123"]["tier"] == "A"
    assert by_sku["00123"]["status"] == "ok"
    assert by_sku["00123"]["forecast_7d"] >= 0

    assert by_sku["00456"]["tier"] == "B"
    assert by_sku["00456"]["status"] == "tidak_menentu"
    assert by_sku["00456"]["forecast_7d"] is None
    assert by_sku["00456"]["qty_56"] == 20.0

    assert by_sku["00789"]["tier"] == "C"
    assert by_sku["00789"]["status"] == "riwayat_kurang"
    assert by_sku["00789"]["forecast_7d"] is None

    assert by_sku["00999"]["status"] == "tidak_laku_30_hari"
    assert by_sku["00999"]["forecast_7d"] is None

    assert by_sku["00000"]["tier"] == "C"
    assert by_sku["00000"]["status"] == "riwayat_kurang"
    assert by_sku["00000"]["last_sale_date"] is None


def test_forecast_rejects_future_date_and_short_history(client: TestClient):
    as_of = date(2026, 11, 30)
    start = date(2026, 10, 6)

    # Future leakage > as_of_date -> HTTP 422 envelope
    bad_err = _assert_err(
        client.post(
            "/forecast",
            json={
                "as_of_date": str(as_of),
                "start_date": str(start),
                "sales": [{"sku_id": "001", "date": "2026-12-01", "qty": 3.0}],
            },
        ),
        422,
    )
    assert bad_err["data"] is None

    # Pydantic validation error -> HTTP 422 envelope with field list in `data`
    pydantic_err = _assert_err(client.post("/forecast", json={"sales": []}), 422)
    assert isinstance(pydantic_err["data"], list) and len(pydantic_err["data"]) > 0

    # Store history < 56 days -> all SKUs become riwayat_kurang
    short_data = _unwrap_ok(
        client.post(
            "/forecast",
            json={
                "as_of_date": str(as_of),
                "start_date": str(start),
                "sales": _make_sales("001", as_of, [(d, 5.0) for d in range(15)]),
                "history_days": 20,
            },
        )
    )
    assert short_data["items"][0]["status"] == "riwayat_kurang"
    assert short_data["items"][0]["forecast_7d"] is None


def test_restock_per_class_tier_b_and_flags(client: TestClient):
    payload = {
        "origin_date": "2026-12-01",
        "as_of_date": "2026-12-01",
        "items": [
            # Tier A smooth critical (daily_rate=10, days_left=1.5 <= lead_time=2)
            {
                "sku_id": "A_SMOOTH",
                "tier": "A",
                "demand_class": "smooth",
                "forecast_7d": 70.0,
                "current_stock": 15.0,
            },
            # Tier A lumpy with exact same forecast_7d -> must get thicker safety_stock than smooth!
            {
                "sku_id": "A_LUMPY",
                "tier": "A",
                "demand_class": "lumpy",
                "forecast_7d": 70.0,
                "current_stock": 15.0,
            },
            # Tier B -> min_stock = ceil(192 / 4) = 48 (NOT max_weekly_qty_8w=186!)
            {
                "sku_id": "B_ITEM",
                "tier": "B",
                "forecast_7d": None,
                "qty_56": 192.0,
                "max_weekly_qty_8w": 186.0,
                "current_stock": 10.0,
            },
            # Tier C out of stock + negative stock unreliable
            {
                "sku_id": "C_ZERO",
                "tier": "C",
                "forecast_7d": None,
                "current_stock": -2.0,
                "stock_reliability": "Perlu diverifikasi",
            },
        ],
    }
    body = _unwrap_ok(client.post("/restock", json=payload))
    assert body["params_used"]["lead_time_days"] == 2
    assert body["params_used"]["lead_time_is_assumption"] is True
    assert body["is_forecast_outdated"] is False
    assert body["warning"] is None

    by_sku = {item["sku_id"]: item for item in body["items"]}
    a_smooth = by_sku["A_SMOOTH"]
    a_lumpy = by_sku["A_LUMPY"]
    assert a_smooth["status"] == "Kritis"
    assert "coverage_extrapolated" not in a_smooth["flags"]
    assert "reason_codes" not in a_smooth
    assert "kiriman" in a_smooth["summary"].lower()
    assert a_lumpy["safety_stock"] > a_smooth["safety_stock"]
    assert a_lumpy["suggested_order"] > a_smooth["suggested_order"]

    b_item = by_sku["B_ITEM"]
    assert b_item["target_stock"] == 48.0
    assert b_item["suggested_order"] == 38
    assert b_item["status"] == "Segera restock"
    assert "rough_estimate_tier_b" in b_item["flags"]
    assert "Tier B" in b_item["summary"]

    c_zero = by_sku["C_ZERO"]
    assert c_zero["status"] == "Cek manual"
    assert c_zero["suggested_order"] == 0
    assert "stock_unreliable" in c_zero["flags"]
    assert "manual_check" in c_zero["flags"]
    assert "stock opname" in c_zero["summary"].lower()


def test_forecast_rejects_duplicate_and_restock_modes_and_stale(client: TestClient):
    as_of = date(2026, 11, 30)
    start = date(2026, 10, 6)
    _assert_err(
        client.post(
            "/forecast",
            json={
                "as_of_date": str(as_of),
                "start_date": str(start),
                "sales": [
                    {"sku_id": "001", "date": "2026-11-29", "qty": 2.0},
                    {"sku_id": "001", "date": "2026-11-29", "qty": 3.0},
                ],
            },
        ),
        422,
    )

    # Zero forecast_7d -> days_left is None (no JSON Infinity), response-level warning when >7d old
    body = _unwrap_ok(
        client.post(
            "/restock",
            json={
                "origin_date": "2026-12-01",
                "as_of_date": "2026-12-10",
                "params": {"safety_mode": "percent", "safety_percent": 0.2, "lead_time_days": 3, "review_period_days": 7},
                "items": [
                    {"sku_id": "A_ZERO_PRED", "tier": "A", "demand_class": "smooth", "forecast_7d": 0.0, "current_stock": 5.0},
                    {"sku_id": "A_SOON", "tier": "A", "demand_class": "smooth", "forecast_7d": 70.0, "current_stock": 40.0},
                    {"sku_id": "A_SAFE", "tier": "A", "demand_class": "smooth", "forecast_7d": 70.0, "current_stock": 150.0},
                ],
            },
        )
    )
    assert body["params_used"]["lead_time_is_assumption"] is False
    assert body["is_forecast_outdated"] is True
    assert "9 hari" in body["warning"]
    by_sku = {item["sku_id"]: item for item in body["items"]}

    assert by_sku["A_ZERO_PRED"]["days_left"] is None
    assert "stale_forecast" not in by_sku["A_ZERO_PRED"]["flags"]

    # lead_time=3, daily_rate=10, safety=0.2*70=14 -> reorder_point=44, target=114
    assert by_sku["A_SOON"]["status"] == "Segera restock"
    assert by_sku["A_SOON"]["suggested_order"] == 74
    assert by_sku["A_SAFE"]["status"] == "Aman"
    assert by_sku["A_SAFE"]["suggested_order"] == 0
    assert "belum perlu beli" in by_sku["A_SAFE"]["summary"]


def test_api_key_auth_guard(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    saved_key = client.headers.pop("X-API-Key")
    try:
        _unwrap_ok(client.get("/health"))
        _assert_err(client.get("/forecast"), 401)
        _assert_err(client.post("/forecast", json={"as_of_date": "2026-11-30", "start_date": "2026-10-06", "sales": []}), 401)
        _assert_err(client.post("/restock", json={"items": [], "origin_date": "2026-12-01"}), 401)

        client.headers["X-API-Key"] = "wrong-key"
        _assert_err(client.get("/forecast"), 401)

        client.headers["X-API-Key"] = saved_key
        monkeypatch.delenv("SUNMART_API_KEY", raising=False)
        _assert_err(client.get("/forecast"), 503)
    finally:
        client.headers["X-API-Key"] = saved_key


def test_forecast_with_products_and_restock_metadata(client: TestClient):
    as_of = date(2026, 11, 30)
    start = date(2026, 10, 6)
    body = _unwrap_ok(
        client.post(
            "/forecast",
            json={
                "as_of_date": str(as_of),
                "start_date": str(start),
                "products": [
                    {"sku_id": "00123", "item_name": "Beras 5kg", "category": "Sembako"},
                    {"sku_id": "00000", "item_name": "Teh Celup", "category": "Minuman"},
                ],
                "sales": _make_sales("00123", as_of, [(d, 5.0) for d in range(50)]),
            },
        )
    )
    assert body["saved_to_store"] is False

    by_sku = {item["sku_id"]: item for item in body["items"]}
    assert set(by_sku.keys()) == {"00123", "00000"}
    assert by_sku["00123"]["item_name"] == "Beras 5kg"
    assert by_sku["00123"]["category"] == "Sembako"
    assert by_sku["00123"]["tier"] == "A"
    assert by_sku["00000"]["item_name"] == "Teh Celup"
    assert by_sku["00000"]["category"] == "Minuman"
    assert by_sku["00000"]["tier"] == "C"
    assert by_sku["00000"]["status"] == "riwayat_kurang"

    restock_data = _unwrap_ok(
        client.post(
            "/restock",
            json={
                "as_of_date": str(as_of),
                "items": [
                    {**by_sku["00123"], "current_stock": 10.0},
                    {**by_sku["00000"], "current_stock": 0.0},
                ],
            },
        )
    )
    assert restock_data["origin_date"] is None
    r_by_sku = {item["sku_id"]: item for item in restock_data["items"]}
    assert r_by_sku["00123"]["item_name"] == "Beras 5kg"
    assert r_by_sku["00123"]["category"] == "Sembako"
    assert r_by_sku["00000"]["item_name"] == "Teh Celup"
    assert r_by_sku["00000"]["category"] == "Minuman"


def test_supabase_store_post_and_get_forecast(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    _assert_err(client.get("/forecast"), 503)

    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co/rest/v1/")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "sb-service-test")
    assert _unwrap_ok(client.get("/health"))["supabase_configured"] is True

    real_client = httpx.Client
    calls: list[dict] = []
    stored_header: dict = {}
    stored_items: list[dict] = []
    fail_supabase = False

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append({
            "method": req.method,
            "path": req.url.path,
            "params": dict(req.url.params),
            "headers": dict(req.headers),
        })
        assert req.headers.get("apikey") == "sb-service-test"
        assert req.headers.get("authorization") == "Bearer sb-service-test"
        if fail_supabase:
            return httpx.Response(500, json={"message": "upstream error"})
        if req.method == "POST" and req.url.path == "/rest/v1/forecasts":
            stored_header["row"] = {"id": 42, **json.loads(req.content)}
            return httpx.Response(201, json=[stored_header["row"]])
        if req.method == "POST" and req.url.path == "/rest/v1/forecast_items":
            stored_items.extend(json.loads(req.content))
            return httpx.Response(201)
        if req.method == "GET" and req.url.path == "/rest/v1/forecasts":
            origin_filter = req.url.params.get("origin_date")
            if origin_filter and origin_filter != f"eq.{stored_header['row']['origin_date']}":
                return httpx.Response(200, json=[])
            return httpx.Response(200, json=[stored_header["row"]])
        if req.method == "GET" and req.url.path == "/rest/v1/forecast_items":
            matched = [r for r in stored_items if r["tier"] == "A"]
            return httpx.Response(
                200,
                json=matched,
                headers={"content-range": f"0-{max(len(matched) - 1, 0)}/{len(matched)}"},
            )
        return httpx.Response(404)

    monkeypatch.setattr(
        forecast_store.httpx,
        "Client",
        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
    )

    as_of = date(2026, 11, 30)
    post_data = _unwrap_ok(
        client.post(
            "/forecast",
            json={
                "as_of_date": str(as_of),
                "start_date": "2026-10-06",
                "products": [
                    {"sku_id": "00123", "item_name": "Beras 5kg", "category": "Sembako"},
                    {"sku_id": "00000", "item_name": "Teh Celup", "category": "Minuman"},
                ],
                "sales": _make_sales("00123", as_of, [(d, 5.0) for d in range(50)]),
            },
        )
    )
    assert post_data["saved_to_store"] is True
    assert stored_header["row"]["origin_date"] == "2026-12-01"
    assert len(stored_items) == 2
    assert all(row["forecast_id"] == 42 for row in stored_items)
    assert calls[0]["path"] == "/rest/v1/forecasts"
    assert calls[0]["params"]["on_conflict"] == "origin_date"
    assert calls[0]["headers"]["prefer"] == "resolution=merge-duplicates,return=representation"
    assert calls[1]["path"] == "/rest/v1/forecast_items"
    assert calls[1]["params"]["on_conflict"] == "forecast_id,sku_id"
    assert calls[1]["headers"]["prefer"] == "resolution=merge-duplicates,return=minimal"

    data = _unwrap_ok(client.get("/forecast", params={"q": "Beras", "tier": "A", "limit": 10, "offset": 0}))
    assert data["origin_date"] == "2026-12-01"
    assert data["model_version"].startswith("xgboost_tweedie_")
    assert data["total"] == 1
    assert len(data["items"]) == 1
    assert data["items"][0]["sku_id"] == "00123"
    assert data["items"][0]["item_name"] == "Beras 5kg"
    assert data["items"][0]["category"] == "Sembako"

    list_call = calls[-1]
    assert list_call["path"] == "/rest/v1/forecast_items"
    assert list_call["params"]["forecast_id"] == "eq.42"
    assert list_call["params"]["tier"] == "eq.A"
    assert list_call["params"]["or"] == "(sku_id.ilike.*Beras*,item_name.ilike.*Beras*)"
    assert list_call["params"]["limit"] == "10"
    assert list_call["params"]["offset"] == "0"

    empty_data = _unwrap_ok(client.get("/forecast", params={"origin_date": "2099-01-01"}))
    assert empty_data["total"] == 0
    assert empty_data["items"] == []

    fail_supabase = True
    err_502 = _assert_err(client.get("/forecast"), 502)
    assert "upstream error" in err_502["message"]

    # Non-JWT `sb_secret_*` key must omit `Authorization: Bearer`
    assert forecast_store._headers("sb_secret_abc") == {"apikey": "sb_secret_abc", "Content-Type": "application/json"}
