"""Four read-only tools for Sun Mart AI agent with Python-side aggregation and Top-N caps."""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError

from sunmart_agent.rag.retriever import RAGError, search_knowledge as rag_search_knowledge
from sunmart_agent.tools.mock_inventory import (
    MOCK_FORECAST_DEFAULTS,
    default_mock_origin,
    query_mock_products,
    synthetic_stock_for_sku,
)
from sunmart_api.schemas.restock import RestockParams
from sunmart_api.services.forecast import load_config
from sunmart_api.services.forecast_store import fetch_forecasts
from sunmart_api.services.restock import run_restock
from sunmart_api.services.supabase_client import SupabaseConfigError

MAX_TOOL_ITEMS = 20
STATUS_PRIORITY = {"Kritis": 0, "Segera restock": 1, "Cek manual": 2, "Aman": 3}

TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "name": "get_products",
        "description": (
            "Ambil daftar produk dan stok terkini dari backend inventaris (atau mock sementara). "
            "Selalu gunakan filter query, category, atau stock_status agar hasilnya ringkas."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "query": {"type": "STRING", "description": "Cari substring nama barang atau sku_id."},
                "category": {"type": "STRING", "description": "Filter kategori barang persis."},
                "stock_status": {
                    "type": "STRING",
                    "enum": ["minus", "menipis", "aman"],
                    "description": "Filter status stok terkini.",
                },
                "limit": {"type": "INTEGER", "description": "Maksimal item yang dikembalikan (1-20)."},
            },
        },
    },
    {
        "name": "get_demand_forecast",
        "description": (
            "Baca hasil perkiraan permintaan 7 hari ke depan tersimpan dari Supabase "
            "(selaras filter GET /forecast). Gunakan sort_by='terjarang' untuk barang yang paling jarang dibeli."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "query": {"type": "STRING", "description": "Cari nama produk atau sku_id."},
                "sku_id": {"type": "STRING", "description": "Filter tepat satu sku_id."},
                "tier": {"type": "STRING", "enum": ["A", "B", "C"], "description": "Filter tier produk (opsional; kosongkan untuk semua tier)."},
                "status": {
                    "type": "STRING",
                    "enum": ["ok", "tidak_menentu", "riwayat_kurang", "tidak_laku_30_hari"],
                    "description": "Filter status forecast.",
                },
                "origin_date": {"type": "STRING", "description": "Tanggal snapshot YYYY-MM-DD (opsional)."},
                "sort_by": {
                    "type": "STRING",
                    "enum": ["terlaris", "terjarang"],
                    "description": "Urutan hasil: terlaris (default) atau terjarang (sold_days_56 & qty_56 terkecil).",
                },
                "offset": {"type": "INTEGER", "description": "Mulai indeks ke-N untuk halaman berikutnya (>= 0)."},
                "limit": {"type": "INTEGER", "description": "Maksimal item (1-20)."},
            },
        },
    },
    {
        "name": "get_restock_recommendation",
        "description": (
            "Hitung prioritas restock (Kritis, Segera restock, Aman, Cek manual), ringkasan total, "
            "target_stock, safety_stock, reorder_point, sisa hari stok, saran beli (suggested_order), "
            "serta konteks tier, demand_class, qty_56, max_weekly_qty_8w, dan flags/risiko data. "
            "Parameter simulasi bersifat opsional (default mengikuti pengaturan toko)."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "query": {"type": "STRING", "description": "Cari nama produk atau sku_id tertentu (opsional)."},
                "status_filter": {
                    "type": "STRING",
                    "enum": ["prioritas", "Kritis", "Segera restock", "Cek manual", "Aman", "semua"],
                    "description": "prioritas = Kritis + Segera restock + Cek manual.",
                },
                "only_unreliable": {
                    "type": "BOOLEAN",
                    "description": "True untuk hanya menampilkan stok minus / perlu stock opname.",
                },
                "origin_date": {"type": "STRING", "description": "Tanggal snapshot YYYY-MM-DD (opsional)."},
                "safety_mode": {
                    "type": "STRING",
                    "enum": ["service_level", "percent"],
                    "description": "Opsional simulasi mode stok pengaman (biarkan kosong untuk default toko).",
                },
                "service_level": {"type": "NUMBER", "description": "Opsional simulasi tingkat layanan: 0.8, 0.9, atau 0.95."},
                "safety_percent": {"type": "NUMBER", "description": "Opsional persentase pengaman untuk mode percent (mis. 0.2)."},
                "lead_time_days": {"type": "INTEGER", "description": "Opsional simulasi lama pengiriman pemasok dalam hari (>= 0)."},
                "review_period_days": {"type": "INTEGER", "description": "Opsional simulasi jarak cek/pesan ulang dalam hari (>= 1)."},
                "limit": {"type": "INTEGER", "description": "Maksimal item teratas (1-20)."},
            },
        },
    },
    {
        "name": "search_knowledge",
        "description": (
            "Cari panduan sistem, arti status restock/forecast, arti flags (seperti stock_unreliable), "
            "arti Tier A/B/C, jenis permintaan (smooth/erratic/intermittent/lumpy), dan rumus restock."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "query": {"type": "STRING", "description": "Pertanyaan atau kata kunci panduan yang dicari."},
                "top_k": {"type": "INTEGER", "description": "Jumlah potongan dokumen (1-6)."},
            },
            "required": ["query"],
        },
    },
]


def _clamp_limit(limit: int | None, default: int = 15, ceiling: int = MAX_TOOL_ITEMS) -> int:
    if limit is None:
        return default
    return max(1, min(int(limit), ceiling))


def _backend_config() -> tuple[str, str]:
    base = os.getenv("BACKEND_API_BASE_URL", "").strip().rstrip("/")
    token = os.getenv("BACKEND_SERVICE_TOKEN", "").strip()
    return base, token


def _fetch_backend_stock_page(
    base_url: str,
    token: str,
    query: str | None = None,
    category: str | None = None,
    stock_status: str | None = None,
    page: int = 1,
    size: int = 15,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    params: dict[str, str] = {"page": str(page), "size": str(size)}
    if query:
        params["q"] = query
    if category:
        params["category"] = category
    if stock_status:
        params["status"] = stock_status

    owns_client = client is None
    http = client or httpx.Client(timeout=15.0)
    try:
        resp = http.get(f"{base_url}/stock", params=params, headers=headers)
        resp.raise_for_status()
        return resp.json()
    finally:
        if owns_client:
            http.close()


def get_products(
    query: str | None = None,
    category: str | None = None,
    stock_status: str | None = None,
    limit: int = 15,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Read product stock status from Full-Stack backend or temporary synthetic mock."""
    safe_limit = _clamp_limit(limit)
    base_url, token = _backend_config()
    if not base_url:
        return query_mock_products(query=query, category=category, stock_status=stock_status, limit=safe_limit)

    try:
        page_data = _fetch_backend_stock_page(
            base_url=base_url,
            token=token,
            query=query,
            category=category,
            stock_status=stock_status,
            page=1,
            size=safe_limit,
            client=client,
        )
        items = page_data.get("items", [])
        return {
            "is_mock": False,
            "total_matching": int(page_data.get("total", len(items))),
            "items": [
                {
                    "sku_id": str(it.get("sku") or it.get("sku_id", "")),
                    "name": it.get("name") or it.get("item_name"),
                    "category": it.get("category"),
                    "current_stock": float(it.get("current_stock", 0.0)),
                    "min_stock": it.get("min_stock"),
                    "status": it.get("status"),
                }
                for it in items[:safe_limit]
            ],
        }
    except httpx.HTTPError:
        return {"is_mock": False, "error": "Gagal mengakses data stok dari layanan inventaris saat ini.", "items": []}


def _parse_optional_date(raw: str | None) -> date | None:
    if not raw or not str(raw).strip():
        return None
    return date.fromisoformat(str(raw).strip())


def _forecast_sort_key(row: dict[str, Any], sort_by: str) -> tuple[Any, ...]:
    if sort_by == "terjarang":
        tier_rank = {"C": 0, "B": 1, "A": 2}
        return (
            tier_rank.get(str(row.get("tier", "C")), 9),
            int(row.get("sold_days_56") or 0),
            float(row.get("qty_56") or 0.0),
            float(row["forecast_7d"]) if row.get("forecast_7d") is not None else -1.0,
            str(row.get("sku_id", "")),
        )
    tier_rank = {"A": 0, "B": 1, "C": 2}
    fc = float(row["forecast_7d"]) if row.get("forecast_7d") is not None else -1.0
    return (tier_rank.get(str(row.get("tier", "C")), 9), -fc, str(row.get("sku_id", "")))


def get_demand_forecast(
    query: str | None = None,
    sku_id: str | None = None,
    tier: str | None = None,
    status: str | None = None,
    origin_date: str | None = None,
    sort_by: str = "terlaris",
    offset: int = 0,
    limit: int = 15,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Read compact Top-N forecast rows from Supabase (falls back to mock if unconfigured)."""
    safe_limit = _clamp_limit(limit)
    safe_offset = max(0, int(offset or 0))
    safe_sort = "terjarang" if sort_by == "terjarang" else "terlaris"
    try:
        parsed_origin = _parse_optional_date(origin_date)
    except ValueError:
        return {"is_mock": False, "error": "Format origin_date harus YYYY-MM-DD.", "items": []}

    try:
        data = fetch_forecasts(
            origin_date=parsed_origin,
            sku_id=sku_id,
            q=query,
            tier=tier,
            status=status,
            sort_by=safe_sort,
            limit=safe_limit,
            offset=safe_offset,
            client=client,
        )
        return {
            "is_mock": False,
            "origin_date": str(data["origin_date"]) if data.get("origin_date") else None,
            "model_version": data.get("model_version"),
            "total_matching": int(data.get("total", 0)),
            "items": [
                {
                    "sku_id": it["sku_id"],
                    "item_name": it.get("item_name"),
                    "category": it.get("category"),
                    "tier": it["tier"],
                    "demand_class": it["demand_class"],
                    "status": it["status"],
                    "forecast_7d": it["forecast_7d"],
                    "sold_days_56": it.get("sold_days_56"),
                    "qty_56": it.get("qty_56"),
                    "max_weekly_qty_8w": it.get("max_weekly_qty_8w"),
                    "last_sale_date": it.get("last_sale_date"),
                }
                for it in data.get("items", [])[:safe_limit]
            ],
        }
    except SupabaseConfigError:
        rows = list(MOCK_FORECAST_DEFAULTS)
        if sku_id:
            rows = [r for r in rows if r["sku_id"] == sku_id]
        if tier:
            rows = [r for r in rows if r["tier"] == tier]
        if status:
            rows = [r for r in rows if r["status"] == status]
        if query and query.strip():
            needle = query.strip().lower()
            rows = [r for r in rows if needle in r["sku_id"].lower() or needle in (r.get("item_name") or "").lower()]
        rows.sort(key=lambda r: _forecast_sort_key(r, safe_sort))
        return {
            "is_mock": True,
            "note": "Memakai data forecast simulasi sementara.",
            "origin_date": str(default_mock_origin()),
            "total_matching": len(rows),
            "items": rows[safe_offset : safe_offset + safe_limit],
        }
    except RuntimeError:
        return {"is_mock": False, "error": "Gagal membaca data perkiraan permintaan saat ini.", "items": []}


def _load_forecast_candidates(
    query: str | None,
    origin_date: date | None,
    client: httpx.Client | None,
) -> tuple[list[dict[str, Any]], date, bool]:
    """Fetch forecast candidates from Supabase (Tier A+B when unfiltered) or mock defaults."""
    try:
        if query and query.strip():
            res = fetch_forecasts(origin_date=origin_date, q=query.strip(), limit=100, offset=0, client=client)
            rows = res.get("items", [])
            origin = date.fromisoformat(str(res["origin_date"])) if res.get("origin_date") else (origin_date or default_mock_origin())
            return rows, origin, False

        combined: list[dict[str, Any]] = []
        origin_val: date | None = origin_date
        for t in ("A", "B"):
            for offset in (0, 1000):
                res = fetch_forecasts(origin_date=origin_date, tier=t, limit=1000, offset=offset, client=client)
                if origin_val is None and res.get("origin_date"):
                    origin_val = date.fromisoformat(str(res["origin_date"]))
                batch = res.get("items", [])
                combined.extend(batch)
                if len(batch) < 1000:
                    break
        if combined:
            return combined, origin_val or default_mock_origin(), False
        return list(MOCK_FORECAST_DEFAULTS), default_mock_origin(), True
    except SupabaseConfigError:
        return list(MOCK_FORECAST_DEFAULTS), default_mock_origin(), True


def _load_backend_stock_map(
    base_url: str,
    token: str,
    query: str | None,
    client: httpx.Client | None,
) -> dict[str, dict[str, Any]]:
    stock_map: dict[str, dict[str, Any]] = {}
    for page in range(1, 21):
        data = _fetch_backend_stock_page(
            base_url=base_url,
            token=token,
            query=query,
            page=page,
            size=500,
            client=client,
        )
        items = data.get("items", [])
        for it in items:
            sku = str(it.get("sku") or it.get("sku_id", "")).strip()
            if sku:
                stock_map[sku] = it
        if len(items) < 500 or page * 500 >= int(data.get("total", 0)):
            break
    return stock_map


def get_restock_recommendation(
    query: str | None = None,
    status_filter: str = "prioritas",
    only_unreliable: bool = False,
    origin_date: str | None = None,
    safety_mode: str | None = None,
    service_level: float | None = None,
    safety_percent: float | None = None,
    lead_time_days: int | None = None,
    review_period_days: int | None = None,
    limit: int = 15,
    cfg: dict[str, Any] | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Combine forecast snapshot + stock, compute restock in Python, return summary counts + Top-N."""
    safe_limit = _clamp_limit(limit)
    active_cfg = cfg or load_config()
    try:
        parsed_origin = _parse_optional_date(origin_date)
    except ValueError:
        return {"error": "Format origin_date harus YYYY-MM-DD.", "items": []}

    raw_overrides = {
        "safety_mode": safety_mode,
        "service_level": service_level,
        "safety_percent": safety_percent,
        "lead_time_days": lead_time_days,
        "review_period_days": review_period_days,
    }
    non_null = {k: v for k, v in raw_overrides.items() if v is not None}
    try:
        req_params = RestockParams(**non_null).model_dump(exclude_none=True) if non_null else None
    except ValidationError:
        return {"error": "Parameter simulasi restock tidak valid.", "items": []}

    try:
        candidates, snap_origin, is_mock_forecast = _load_forecast_candidates(query, parsed_origin, client)
    except RuntimeError:
        return {"error": "Gagal memuat data perkiraan permintaan saat ini.", "items": []}

    if query and query.strip() and is_mock_forecast:
        needle = query.strip().lower()
        candidates = [
            c for c in candidates if needle in c["sku_id"].lower() or needle in (c.get("item_name") or "").lower()
        ]

    if not candidates:
        return {
            "origin_date": str(snap_origin),
            "counts": {"total_evaluated": 0, "kritis": 0, "segera_restock": 0, "cek_manual": 0, "aman": 0, "perlu_opname": 0},
            "items": [],
        }

    base_url, token = _backend_config()
    is_mock_stock = not bool(base_url)
    stock_map: dict[str, dict[str, Any]] = {}
    if base_url:
        try:
            stock_map = _load_backend_stock_map(base_url, token, query, client)
        except httpx.HTTPError:
            return {"error": "Gagal mengambil data stok terkini dari layanan inventaris.", "items": []}

    candidate_by_sku = {str(c["sku_id"]): c for c in candidates}
    restock_inputs = []
    for idx, c in enumerate(candidates):
        sku = str(c["sku_id"])
        if is_mock_stock:
            cur_stock, reliability = synthetic_stock_for_sku(sku, c.get("forecast_7d"), idx)
        else:
            st = stock_map.get(sku)
            if st is not None:
                cur_stock = float(st.get("current_stock", 0.0))
                reliability = "Perlu diverifikasi" if cur_stock < 0 else "Terverifikasi"
            else:
                cur_stock = 0.0
                reliability = "Belum pernah dicek"

        restock_inputs.append({
            "sku_id": sku,
            "item_name": c.get("item_name"),
            "category": c.get("category"),
            "tier": c["tier"],
            "demand_class": c.get("demand_class"),
            "forecast_7d": c.get("forecast_7d"),
            "qty_56": c.get("qty_56"),
            "max_weekly_qty_8w": c.get("max_weekly_qty_8w"),
            "status": c.get("status"),
            "current_stock": cur_stock,
            "stock_reliability": reliability,
        })

    try:
        result = run_restock(items=restock_inputs, origin_date=snap_origin, cfg=active_cfg, req_params=req_params)
    except ValueError as exc:
        return {"error": str(exc), "items": []}
    all_items = result["items"]
    counts = {
        "total_evaluated": len(all_items),
        "kritis": sum(1 for i in all_items if i["status"] == "Kritis"),
        "segera_restock": sum(1 for i in all_items if i["status"] == "Segera restock"),
        "cek_manual": sum(1 for i in all_items if i["status"] == "Cek manual"),
        "aman": sum(1 for i in all_items if i["status"] == "Aman"),
        "perlu_opname": sum(1 for i in all_items if "stock_unreliable" in i["flags"]),
    }

    filt = all_items
    if only_unreliable:
        filt = [i for i in filt if "stock_unreliable" in i["flags"]]
    sf = (status_filter or "prioritas").strip().lower()
    if sf == "prioritas":
        filt = [i for i in filt if i["status"] in {"Kritis", "Segera restock", "Cek manual"}]
    elif sf != "semua":
        filt = [i for i in filt if i["status"].lower() == sf]

    filt.sort(
        key=lambda i: (
            STATUS_PRIORITY.get(i["status"], 9),
            i["days_left"] if i["days_left"] is not None else 9999.0,
            -int(i["suggested_order"]),
        )
    )
    compact_items = []
    for i in filt[:safe_limit]:
        src = candidate_by_sku.get(str(i["sku_id"]), {})
        compact_items.append({
            "sku_id": i["sku_id"],
            "item_name": i.get("item_name"),
            "category": i.get("category"),
            "tier": i["tier"],
            "demand_class": src.get("demand_class"),
            "forecast_status": src.get("status"),
            "status": i["status"],
            "current_stock": i["current_stock"],
            "forecast_7d": i["forecast_7d"],
            "daily_rate": i["daily_rate"],
            "days_left": i["days_left"],
            "safety_stock": i["safety_stock"],
            "reorder_point": i["reorder_point"],
            "target_stock": i["target_stock"],
            "suggested_order": i["suggested_order"],
            "sold_days_56": src.get("sold_days_56"),
            "qty_56": src.get("qty_56"),
            "max_weekly_qty_8w": src.get("max_weekly_qty_8w"),
            "last_sale_date": src.get("last_sale_date"),
            "summary": i["summary"],
            "flags": i["flags"],
        })
    return {
        "origin_date": str(result["origin_date"]) if result.get("origin_date") else None,
        "is_mock": is_mock_forecast or is_mock_stock,
        "is_mock_stock": is_mock_stock,
        "params_used": result["params_used"],
        "counts": counts,
        "items": compact_items,
    }


def _local_corpus_fallback(query: str, top_k: int) -> dict[str, Any]:
    corpus_dir = Path(__file__).resolve().parent.parent / "rag" / "corpus"
    terms = [w.lower() for w in query.split() if len(w) > 2]
    scored: list[tuple[int, dict[str, Any]]] = []
    for path in sorted(corpus_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        low = text.lower()
        score = sum(1 for t in terms if t in low)
        if score > 0:
            scored.append((score, {"source": path.name, "section": path.name, "content": text[:800]}))
    scored.sort(key=lambda pair: -pair[0])
    return {
        "query": query,
        "fallback_local_corpus": True,
        "matches": [item for _, item in scored[:top_k]],
    }


def search_knowledge(query: str, top_k: int = 4, client: httpx.Client | None = None) -> dict[str, Any]:
    """Search Sun Mart knowledge base via Supabase pgvector (with local fallback if unconfigured)."""
    safe_k = max(1, min(int(top_k or 4), 6))
    try:
        return rag_search_knowledge(query=query, top_k=safe_k, client=client)
    except (SupabaseConfigError, RAGError):
        local = _local_corpus_fallback(query, safe_k)
        local["note"] = "Menggunakan panduan lokal tersimpan sementara."
        return local


def execute_tool(
    name: str,
    args: dict[str, Any] | None = None,
    cfg: dict[str, Any] | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Dispatch Gemini functionCall name to the matching read-only tool."""
    params = args or {}
    if name == "get_products":
        return get_products(
            query=params.get("query"),
            category=params.get("category"),
            stock_status=params.get("stock_status"),
            limit=params.get("limit", 15),
            client=client,
        )
    if name == "get_demand_forecast":
        return get_demand_forecast(
            query=params.get("query"),
            sku_id=params.get("sku_id"),
            tier=params.get("tier"),
            status=params.get("status"),
            origin_date=params.get("origin_date"),
            sort_by=params.get("sort_by", "terlaris"),
            offset=params.get("offset", 0),
            limit=params.get("limit", 15),
            client=client,
        )
    if name == "get_restock_recommendation":
        return get_restock_recommendation(
            query=params.get("query"),
            status_filter=params.get("status_filter", "prioritas"),
            only_unreliable=bool(params.get("only_unreliable", False)),
            origin_date=params.get("origin_date"),
            safety_mode=params.get("safety_mode"),
            service_level=params.get("service_level"),
            safety_percent=params.get("safety_percent"),
            lead_time_days=params.get("lead_time_days"),
            review_period_days=params.get("review_period_days"),
            limit=params.get("limit", 15),
            cfg=cfg,
            client=client,
        )
    if name == "search_knowledge":
        return search_knowledge(
            query=str(params.get("query", "")),
            top_k=params.get("top_k", 4),
            client=client,
        )
    return {"error": f"Tool tidak dikenal: {name}"}
