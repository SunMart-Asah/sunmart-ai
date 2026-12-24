"""Synthetic tests for sunmart_api (uses zero confidential Sun Mart data)."""
from __future__ import annotations

import json
from datetime import date, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

from sunmart_agent.tools.backend_client import clear_products_cache
from sunmart_api.main import app
from sunmart_api.services import forecast_store
from sunmart_api.services.telegram_user_store import clear_telegram_users_cache

TEST_API_KEY = "test-sunmart-key"


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.setattr("sunmart_api.main.load_dotenv", lambda *a, **kw: False)
    monkeypatch.setenv("SUNMART_API_KEY", TEST_API_KEY)
    monkeypatch.setenv("FORECAST_SYNC_ENABLED", "false")
    monkeypatch.setenv("FORECAST_SCHEDULE_PATH", str(tmp_path / "forecast_schedule.json"))
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    monkeypatch.delenv("BACKEND_API_BASE_URL", raising=False)
    monkeypatch.delenv("BACKEND_SERVICE_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_ALLOWED_CHAT_IDS", raising=False)
    monkeypatch.delenv("TELEGRAM_ADMIN_CHAT_IDS", raising=False)
    clear_products_cache()
    clear_telegram_users_cache()
    with TestClient(app) as tc:
        tc.headers.update({"X-API-Key": TEST_API_KEY})
        yield tc
    clear_products_cache()
    clear_telegram_users_cache()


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


def test_forecast_sync_pagination_and_schedule_endpoint(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BACKEND_API_BASE_URL", "https://sun-mart-capstone.vercel.app/api")
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "sb_secret_sync_test")

    as_of = date(2026, 11, 30)
    page1_sales = [
        {"date": str(as_of - timedelta(days=d)), "product_id": 1, "sku": "00123", "qty": 3}
        for d in range(25)
    ]
    # Duplicate (sku, date) on offset 0 (3 + 2 = 5) plus an out-of-window row that must be clipped
    page2_sales = [
        {"date": str(as_of - timedelta(days=d)), "product_id": 1, "sku": "00123", "qty": 5}
        for d in range(25, 50)
    ] + [
        {"date": str(as_of), "product_id": 1, "sku": "00123", "qty": 2},
        {"date": str(as_of - timedelta(days=60)), "product_id": 1, "sku": "00123", "qty": 99},
    ]
    total_sales = len(page1_sales) + len(page2_sales)
    simulate_incomplete = False
    stored: dict[str, list[dict]] = {"headers": [], "items": []}

    real_client = httpx.Client

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "sun-mart-capstone.vercel.app" and req.url.path == "/api/ml/products":
            assert req.headers.get("x-api-key") == TEST_API_KEY
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "product_id": 1,
                            "sku": "00123",
                            "barcode": "89900123",
                            "name": "Beras Sync 5kg",
                            "category": "Sembako",
                            "price": "65000",
                            "current_stock": 2.0,
                            "min_stock": 10.0,
                        }
                    ],
                    "total": 1,
                },
            )
        if req.url.host == "sun-mart-capstone.vercel.app" and req.url.path == "/api/ml/sales":
            assert req.headers.get("x-api-key") == TEST_API_KEY
            assert req.url.params["granularity"] == "daily"
            assert req.url.params["origin_date"] == "2026-11-30"
            assert req.url.params["size"] == "10000"
            page = int(req.url.params["page"])
            if page == 1:
                return httpx.Response(200, json={"items": page1_sales, "total": total_sales, "page": 1, "size": 10000})
            if page == 2:
                if simulate_incomplete:
                    return httpx.Response(200, json={"items": [], "total": total_sales, "page": 2, "size": 10000})
                return httpx.Response(200, json={"items": page2_sales, "total": total_sales, "page": 2, "size": 10000})
            return httpx.Response(200, json={"items": [], "total": total_sales, "page": page, "size": 10000})
        if req.url.path == "/rest/v1/forecasts":
            stored["headers"].append(json.loads(req.content))
            return httpx.Response(201, json=[{"id": 77, "origin_date": "2026-12-01"}])
        if req.url.path == "/rest/v1/forecast_items":
            stored["items"].extend(json.loads(req.content))
            return httpx.Response(201, json=[])
        return httpx.Response(404)

    monkeypatch.setattr(httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))

    sync_res = _unwrap_ok(client.post("/forecast/sync", json={"as_of_date": "2026-11-30"}))
    assert sync_res["origin_date"] == "2026-12-01"
    assert sync_res["saved_to_store"] is True
    assert sync_res["sales_rows_fetched"] == total_sales
    assert sync_res["sales_rows_used"] == 50
    assert sync_res["tier_counts"]["A"] == 1
    assert sync_res["restock_counts"]["kritis"] == 1
    assert sync_res["top_critical"][0]["sku_id"] == "00123"
    assert stored["items"][0]["qty_56"] == pytest.approx(202.0)

    # Silent truncation must never happen if backend stops mid-pagination
    simulate_incomplete = True
    err_502 = _assert_err(client.post("/forecast/sync", json={"as_of_date": "2026-11-30"}), 502)
    assert "tidak lengkap" in err_502["message"].lower()

    sched = _unwrap_ok(client.get("/forecast/schedule"))
    assert sched["enabled"] is True
    assert sched["frequency"] == "weekly"
    assert sched["day_of_week"] == "mon"
    assert sched["hour"] == 6 and sched["minute"] == 0
    assert sched["timezone"] == "Asia/Jakarta"


def test_lifespan_starts_and_stops_scheduler_when_enabled(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.setattr("sunmart_api.main.load_dotenv", lambda *a, **kw: False)
    monkeypatch.setenv("SUNMART_API_KEY", TEST_API_KEY)
    monkeypatch.setenv("FORECAST_SYNC_ENABLED", "true")
    monkeypatch.setenv("FORECAST_SCHEDULE_PATH", str(tmp_path / "forecast_schedule.json"))
    with TestClient(app) as tc:
        assert app.state.scheduler_task is not None
        assert not app.state.scheduler_task.done()
        res = _unwrap_ok(tc.get("/forecast/schedule", headers={"X-API-Key": TEST_API_KEY}))
        assert res["scheduler_enabled_env"] is True


def test_telegram_users_rest_api_endpoints(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "sb_secret_users_api")
    monkeypatch.setenv("TELEGRAM_ALLOWED_CHAT_IDS", "12345")
    monkeypatch.setenv("TELEGRAM_ADMIN_CHAT_IDS", "12345")

    db_users: dict[str, dict] = {}
    real_client = httpx.Client

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/rest/v1/telegram_users":
            if req.method == "GET":
                return httpx.Response(200, json=list(db_users.values()))
            if req.method == "POST":
                row = json.loads(req.content)
                saved = {
                    "chat_id": str(row["chat_id"]),
                    "role": row["role"],
                    "label": row.get("label"),
                    "added_by": row.get("added_by"),
                    "created_at": "2026-12-17T23:05:00+07:00",
                }
                db_users[saved["chat_id"]] = saved
                return httpx.Response(201, json=[saved])
            if req.method == "DELETE":
                cid = str(req.url.params.get("chat_id", "")).removeprefix("eq.")
                removed = db_users.pop(cid, None)
                return httpx.Response(200, json=[removed] if removed else [])
        return httpx.Response(404)

    monkeypatch.setattr(httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))

    _assert_err(client.get("/telegram/users", headers={"X-API-Key": "wrong-key"}), 401)
    saved_key = client.headers.pop("X-API-Key")
    try:
        _assert_err(client.get("/telegram/users"), 401)
    finally:
        client.headers["X-API-Key"] = saved_key

    created = _unwrap_ok(
        client.post(
            "/telegram/users",
            json={"chat_id": "555666777", "role": "user", "label": "Kasir 1"},
        )
    )
    assert created["chat_id"] == "555666777" and created["role"] == "user" and created["source"] == "db"

    listed = _unwrap_ok(client.get("/telegram/users"))
    assert listed["total"] == 2
    assert {it["chat_id"]: it["role"] for it in listed["items"]} == {"12345": "admin", "555666777": "user"}

    _assert_err(client.post("/telegram/users", json={"chat_id": "bukan-angka", "role": "user"}), 422)
    _assert_err(client.delete("/telegram/users/12345"), 422)

    deleted = _unwrap_ok(client.delete("/telegram/users/555666777"))
    assert deleted == {"chat_id": "555666777", "deleted": True}
    _assert_err(client.delete("/telegram/users/555666777"), 404)


def test_restock_export_excel_endpoint_sheets_and_filter(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    import io
    from openpyxl import load_workbook

    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "sb_secret_export")
    monkeypatch.setenv("BACKEND_API_BASE_URL", "https://sun-mart-capstone.vercel.app/api")

    real_client = httpx.Client

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "sun-mart-capstone.vercel.app" and req.url.path == "/api/ml/products":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {"product_id": 1, "sku": "SKU-A1", "barcode": "", "name": "Beras Kritis", "category": "Sembako", "price": "60000", "current_stock": 2.0, "min_stock": 10.0},
                        {"product_id": 2, "sku": "SKU-A2", "barcode": "", "name": "Gula Aman", "category": "Sembako", "price": "15000", "current_stock": 500.0, "min_stock": 10.0},
                    ],
                    "total": 2,
                },
            )
        if req.url.path == "/rest/v1/forecasts":
            return httpx.Response(200, json=[{"id": 12, "origin_date": "2026-12-17", "horizon_days": 7, "model_version": "xgboost_tweedie_v1"}])
        if req.url.path == "/rest/v1/forecast_items":
            rows = [
                {"sku_id": "SKU-A1", "item_name": "Beras Kritis", "category": "Sembako", "tier": "A", "demand_class": "smooth", "status": "ok", "forecast_7d": 70.0, "sold_days_56": 50, "qty_56": 450.0, "max_weekly_qty_8w": 80.0, "last_sale_date": "2026-12-16"},
                {"sku_id": "SKU-A2", "item_name": "Gula Aman", "category": "Sembako", "tier": "A", "demand_class": "smooth", "status": "ok", "forecast_7d": 35.0, "sold_days_56": 45, "qty_56": 220.0, "max_weekly_qty_8w": 45.0, "last_sale_date": "2026-12-16"},
                {"sku_id": "SKU-C1", "item_name": "Barang Jarang", "category": "Lain", "tier": "C", "demand_class": "intermittent", "status": "riwayat_kurang", "forecast_7d": None, "sold_days_56": 0, "qty_56": 0.0, "max_weekly_qty_8w": 0.0, "last_sale_date": None},
            ]
            return httpx.Response(200, json=rows, headers={"content-range": "0-2/3"})
        return httpx.Response(404)

    monkeypatch.setattr(httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))

    res_all = client.get("/restock/export")
    assert res_all.status_code == 200
    assert res_all.headers["content-type"] == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    assert "sunmart_restock_2026-12-17.xlsx" in res_all.headers["content-disposition"]

    wb_all = load_workbook(io.BytesIO(res_all.content))
    assert wb_all.sheetnames == ["Restock Prioritas", "Forecast 7 Hari"]
    ws_r = wb_all["Restock Prioritas"]
    ws_f = wb_all["Forecast 7 Hari"]
    assert ws_r.freeze_panes == "A2"
    # Sheet 1 has Tier A/B sorted (SKU-A1 Kritis first, SKU-A2 Aman second); Sheet 2 has all 3 including Tier C
    assert ws_r.max_row == 3
    assert ws_r.cell(row=2, column=2).value == "SKU-A1" and ws_r.cell(row=2, column=7).value == "Kritis"
    assert ws_r.cell(row=3, column=2).value == "SKU-A2" and ws_r.cell(row=3, column=7).value == "Aman"
    assert ws_r.cell(row=3, column=8).value == 500.0
    assert ws_f.max_row == 4
    assert ws_f.cell(row=4, column=2).value == "SKU-C1" and ws_f.cell(row=4, column=5).value == "C"

    res_prio = client.get("/restock/export", params={"status_filter": "prioritas"})
    assert res_prio.status_code == 200
    wb_prio = load_workbook(io.BytesIO(res_prio.content))
    assert wb_prio["Restock Prioritas"].max_row == 2
    assert wb_prio["Forecast 7 Hari"].max_row == 4


def test_trigger_sunmart_restock_sync_pagination_504_retry_and_errors(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    import logging
    from sunmart_api.services.forecast_sync import trigger_sunmart_restock_sync

    monkeypatch.setenv("BACKEND_API_BASE_URL", "https://sun-mart-capstone.vercel.app/api")
    monkeypatch.setenv("BACKEND_SERVICE_TOKEN", "fs-sync-secret")

    # 1) Multi-page pagination until next_offset=None + origin_date only on offset=0
    seen_calls: list[dict] = []
    seen_timeouts: list[float | None] = []
    real_client = httpx.Client

    def make_client(transport_fn):
        def _factory(**kw):
            seen_timeouts.append(kw.get("timeout"))
            return real_client(transport=httpx.MockTransport(transport_fn), **kw)

        return _factory

    def paged_handler(req: httpx.Request) -> httpx.Response:
        assert req.method == "POST"
        assert req.url.host == "sun-mart-capstone.vercel.app"
        assert req.url.path == "/api/restock/ai/sync"
        assert "/restock/ai/forecast" not in req.url.path
        assert "/restock/ai/refresh" not in req.url.path
        assert req.headers.get("x-api-key") == "fs-sync-secret"
        assert req.headers.get("content-type", "").startswith("application/json")
        body = json.loads(req.content)
        seen_calls.append(body)
        if body["offset"] == 0:
            return httpx.Response(200, json={"offset": 0, "done": 1000, "total": 2200, "next_offset": 1000})
        if body["offset"] == 1000:
            return httpx.Response(200, json={"offset": 1000, "done": 2000, "total": 2200, "next_offset": 2000})
        return httpx.Response(200, json={"offset": 2000, "done": 2200, "total": 2200, "next_offset": None})

    monkeypatch.setattr(httpx, "Client", make_client(paged_handler))
    with caplog.at_level(logging.INFO, logger="sunmart_api.services.forecast_sync"):
        ok_out = trigger_sunmart_restock_sync(origin_date=date(2026, 12, 21), limit=1000)

    assert seen_timeouts == [120.0]
    assert ok_out["success"] is True
    assert ok_out["pages"] == 3
    assert ok_out["done"] == 2200
    assert ok_out["total"] == 2200
    assert seen_calls == [
        {"offset": 0, "limit": 1000, "origin_date": "2026-12-21"},
        {"offset": 1000, "limit": 1000},
        {"offset": 2000, "limit": 1000},
    ]
    assert "offset=0 done=1000 total=2200 next_offset=1000" in caplog.text
    assert "offset=2000 done=2200 total=2200 next_offset=None" in caplog.text

    # 2) HTTP 504 shrinks limit (1000 -> 500 -> 250) and retries the same offset
    retry_calls: list[dict] = []

    def retry_504_handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/api/restock/ai/sync"
        body = json.loads(req.content)
        retry_calls.append(body)
        if body["offset"] == 0 and body["limit"] > 250:
            return httpx.Response(504, text="Gateway Timeout")
        if body["offset"] == 0:
            return httpx.Response(200, json={"done": 250, "total": 450, "next_offset": 250})
        return httpx.Response(200, json={"done": 450, "total": 450, "next_offset": None})

    monkeypatch.setenv("BACKEND_API_BASE_URL", "https://sun-mart-capstone.vercel.app")
    monkeypatch.setattr(httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(retry_504_handler), **kw))
    retry_out = trigger_sunmart_restock_sync(origin_date="2026-12-21", limit=1000)
    assert retry_out["success"] is True
    assert retry_out["final_limit"] == 250
    assert retry_out["pages"] == 2
    assert retry_calls == [
        {"offset": 0, "limit": 1000, "origin_date": "2026-12-21"},
        {"offset": 0, "limit": 500, "origin_date": "2026-12-21"},
        {"offset": 0, "limit": 250, "origin_date": "2026-12-21"},
        {"offset": 250, "limit": 250},
    ]

    # 3) Persistent 504 stops once limit <= 50 and returns failure without raising
    always_504_limits: list[int] = []

    def always_504_handler(req: httpx.Request) -> httpx.Response:
        always_504_limits.append(json.loads(req.content)["limit"])
        return httpx.Response(504, text="Upstream Timeout")

    monkeypatch.setattr(httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(always_504_handler), **kw))
    caplog.clear()
    fail_504 = trigger_sunmart_restock_sync(limit=1000)
    assert fail_504["success"] is False
    assert always_504_limits == [1000, 500, 250, 125, 62, 31]
    assert "HTTP 504" in caplog.text

    # 4) ReadTimeout shrinks limit (1000 -> 500) and retries; persistent ReadTimeout stops once limit <= 50
    timeout_retry_limits: list[int] = []

    def timeout_then_ok_handler(req: httpx.Request) -> httpx.Response:
        lim = json.loads(req.content)["limit"]
        timeout_retry_limits.append(lim)
        if lim > 500:
            raise httpx.ReadTimeout("The read operation timed out", request=req)
        return httpx.Response(200, json={"done": 500, "total": 500, "next_offset": None})

    monkeypatch.setattr(httpx, "Client", make_client(timeout_then_ok_handler))
    ok_after_timeout = trigger_sunmart_restock_sync(origin_date="2026-12-21", limit=1000)
    assert ok_after_timeout["success"] is True
    assert ok_after_timeout["final_limit"] == 500
    assert timeout_retry_limits == [1000, 500]

    # 5) Non-504 HTTP error & persistent network timeout are caught and logged without raising
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kw: real_client(transport=httpx.MockTransport(lambda req: httpx.Response(500, text="Server err")), **kw),
    )
    caplog.clear()
    fail_500 = trigger_sunmart_restock_sync()
    assert fail_500["success"] is False
    assert "HTTP 500" in fail_500["error"]
    assert "HTTP 500" in caplog.text

    always_timeout_limits: list[int] = []

    def timeout_handler(req: httpx.Request) -> httpx.Response:
        always_timeout_limits.append(json.loads(req.content)["limit"])
        raise httpx.ReadTimeout("timed out", request=req)

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kw: real_client(transport=httpx.MockTransport(timeout_handler), **kw),
    )
    caplog.clear()
    fail_net = trigger_sunmart_restock_sync(limit=1000)
    assert fail_net["success"] is False
    assert always_timeout_limits == [1000, 500, 250, 125, 62, 31]
    assert "timed out" in fail_net["error"]
    assert "timed out" in caplog.text

    # 6) Default limit is 125 and _RESTOCK_SYNC_LOCK prevents overlapping sync runs
    from sunmart_api.services import forecast_sync

    default_limits: list[int] = []
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kw: real_client(
            transport=httpx.MockTransport(
                lambda req: (
                    default_limits.append(json.loads(req.content)["limit"])
                    or httpx.Response(200, json={"done": 10, "total": 10, "next_offset": None})
                )
            ),
            **kw,
        ),
    )
    default_out = trigger_sunmart_restock_sync()
    assert default_out["success"] is True
    assert default_limits == [125]

    assert forecast_sync._RESTOCK_SYNC_LOCK.acquire(blocking=False)
    try:
        busy_out = trigger_sunmart_restock_sync()
        assert busy_out["success"] is False and busy_out["busy"] is True
    finally:
        forecast_sync._RESTOCK_SYNC_LOCK.release()


def test_scheduled_monday_tick_calls_restock_sync_after_locks_released(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    from datetime import datetime
    from sunmart_api.services import forecast_sync, scheduler

    monkeypatch.setenv("BACKEND_API_BASE_URL", "https://sun-mart-capstone.vercel.app/api")
    monkeypatch.setenv("BACKEND_SERVICE_TOKEN", "fs-sched-key")
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "sb_secret_sched")

    mon_due = datetime(2026, 12, 21, 6, 5, tzinfo=forecast_sync.WIB_TZ)
    as_of = date(2026, 12, 20)
    monkeypatch.setattr(forecast_sync, "yesterday_wib", lambda: as_of)
    sales_rows = [{"date": str(as_of - timedelta(days=d)), "sku": "00123", "qty": 4} for d in range(20)]

    backend_sync_calls: list[dict] = []
    notifications: list[str] = []
    fail_ml_sales = False
    fail_restock_sync = True  # Must NOT cause forecast schedule state to fail
    real_client = httpx.Client

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/ml/products":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "product_id": 1,
                            "sku": "00123",
                            "barcode": "",
                            "name": "Gula Senin",
                            "category": "Sembako",
                            "price": "12000",
                            "current_stock": 1.0,
                            "min_stock": 5.0,
                        }
                    ],
                    "total": 1,
                },
            )
        if req.url.path == "/api/ml/sales":
            if fail_ml_sales:
                return httpx.Response(500, text="ml sales down")
            return httpx.Response(200, json={"items": sales_rows, "total": len(sales_rows), "page": 1, "size": 10000})
        if req.url.path == "/rest/v1/forecasts":
            return httpx.Response(201, json=[{"id": 91, "origin_date": "2026-12-21"}])
        if req.url.path == "/rest/v1/forecast_items":
            return httpx.Response(201, json=[])
        if req.url.path == "/api/restock/ai/sync":
            assert not forecast_sync._SYNC_LOCK.locked()
            assert not scheduler._STATE_LOCK.locked()
            assert req.headers.get("x-api-key") == "fs-sched-key"
            backend_sync_calls.append(json.loads(req.content))
            if fail_restock_sync:
                return httpx.Response(500, text="fs sync failed")
            return httpx.Response(200, json={"done": 1, "total": 1, "next_offset": None})
        return httpx.Response(404)

    monkeypatch.setattr(httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))

    # 1) Forecast succeeds + FS backend sync returns 500 -> locks released, sync called, forecast status stays success
    ran = scheduler.run_scheduled_tick(now=mon_due, notifier=notifications.append)
    assert ran is True
    assert backend_sync_calls == [{"offset": 0, "limit": 125, "origin_date": "2026-12-21"}]
    state = scheduler.load_schedule()
    assert state["last_status"] == "success"
    assert state["last_origin_date"] == "2026-12-21"
    assert state["last_error"] is None
    assert notifications and "Terjadwal Otomatis" in notifications[-1]

    # 2) Manual POST /forecast/sync also triggers /api/restock/ai/sync after lock release
    backend_sync_calls.clear()
    fail_restock_sync = False
    manual_res = _unwrap_ok(client.post("/forecast/sync", json={"as_of_date": "2026-12-20"}))
    assert manual_res["saved_to_store"] is True
    assert backend_sync_calls == [{"offset": 0, "limit": 125, "origin_date": "2026-12-21"}]

    # 3) Forecast fails -> /api/restock/ai/sync must NOT be called
    backend_sync_calls.clear()
    fail_ml_sales = True
    fail_restock_sync = False
    tue_sched = scheduler.update_schedule(day_of_week="tue", now=mon_due)
    assert tue_sched["day_of_week"] == "tue"
    tue_due = datetime(2026, 12, 22, 6, 5, tzinfo=forecast_sync.WIB_TZ)
    assert scheduler.run_scheduled_tick(now=tue_due, notifier=notifications.append) is True
    assert backend_sync_calls == []
    assert scheduler.load_schedule()["last_status"] == "error"
    assert "Auto-forecast terjadwal gagal" in notifications[-1]
