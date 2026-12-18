"""Synthetic stock mock fallback for 20 sample Sun Mart SKUs until backend stock API is configured."""
from __future__ import annotations

from datetime import date
from typing import Any

# (sku_id, name, category, tier, demand_class, forecast_7d, sold_days_56, qty_56, max_weekly_qty_8w, last_sale_date, current_stock, min_stock)
_SEED_ITEMS: list[tuple[str, str, str, str, str, float, int, float, float, str, float, float]] = [
    ("4987176299062", "Pantene_SHP AD+BIotin 160ml+70ml", "PRF", "A", "smooth", 62.11, 56, 489.0, 82.0, "2026-11-30", 32.0, 40.0),
    ("6922130108040", "Totole_Moku Cing 20x400g", "BMB", "A", "smooth", 159.69, 56, 1225.0, 190.0, "2026-11-30", 80.0, 100.0),
    ("800142384613", "Makarizo_Creambath Olive Extract 12x60ml", "CR", "A", "smooth", 2250.19, 56, 18268.0, 2841.0, "2026-11-30", 180.0, 650.0),
    ("8850124093363", "PURINA_Alpo Adult Beef,Vegetable 6x1.3kg", "MKN", "A", "erratic", 71.69, 48, 579.0, 174.0, "2026-11-29", 220.0, 50.0),
    ("8885012970204", "MUTouch_BL Red Snow12x400ml", "BL", "A", "smooth", 129.2, 56, 1010.0, 145.0, "2026-11-30", 320.0, 80.0),
    ("8991102305402", "OT_Wafer Tango Long Vanilla&Milk 8(20x19g)", "WFR", "A", "erratic", 116.33, 52, 1135.0, 368.0, "2026-11-30", -4.0, 35.0),
    ("8992771008878", "Pigeon_Teens TwoWayCake Fair Yellow", "COSM", "A", "smooth", 178.92, 56, 1419.0, 220.0, "2026-11-30", 85.0, 110.0),
    ("8992775319185", "GF_Chocolatos Hollanda Wafer 6x340g", "BSK", "A", "lumpy", 39.62, 30, 552.0, 185.0, "2026-11-30", 140.0, 35.0),
    ("8993110071119", "SoNice_Sosis Ayam 6(24x20g)", "SOS", "A", "smooth", 374.33, 56, 2725.0, 404.0, "2026-11-30", 30.0, 110.0),
    ("8993417115240", "Eskulin_Body Mist Sparking Yellow 24x125ml", "COL", "A", "smooth", 87.06, 55, 652.0, 104.0, "2026-11-30", 240.0, 60.0),
    ("8996006852045", "Prima_air mineral 24x600ml", "MNM", "A", "erratic", 90.87, 46, 874.0, 162.0, "2026-11-30", 12.0, 30.0),
    ("8997002057212", "Naraya_Permen Manggo Candy", "PRM", "A", "smooth", 67.92, 55, 518.0, 84.0, "2026-11-30", 190.0, 45.0),
    ("8998009017827", "UJ_Ultra Milk Moka 12x750ml", "UHT", "A", "smooth", 74.68, 55, 587.0, 104.0, "2026-11-30", 210.0, 50.0),
    ("8998866618670", "Wings_SoKlin Korean Camellia Softergent Pwd 12x800g", "DTJ", "A", "smooth", 137.73, 56, 1029.0, 164.0, "2026-11-30", 60.0, 85.0),
    ("8999099919633", "Sgm_LLM+ Presinutri 24x200g", "SS", "A", "erratic", 60.36, 51, 587.0, 153.0, "2026-11-30", 8.0, 20.0),
    ("8999999617097", "Rinso_Perfume Essence 54(3+1X80g)", "DTJ", "A", "erratic", 192.24, 56, 1449.0, 321.0, "2026-11-30", 110.0, 140.0),
    ("GS14", "Gelas_Starindo 14oz Cembung 40(50x14Oz)", "GLS", "A", "lumpy", 77.73, 38, 482.0, 159.0, "2026-11-30", -2.0, 20.0),
    ("IndraLove", "Indra_Jelly Love 12x4s", "JL", "A", "smooth", 251.51, 56, 1886.0, 283.0, "2026-11-30", 0.0, 75.0),
    ("LL13", "Lalan_Kue Cetak Mawar", "MKN", "A", "smooth", 89.74, 55, 693.0, 108.0, "2026-11-30", 230.0, 60.0),
    ("RMMenteB", "RM_Kacang Mente Besar", "SNACK", "A", "erratic", 143.44, 55, 1108.0, 234.0, "2026-11-30", 70.0, 95.0),
]


def _mock_product(sku: str, name: str, cat: str, current_stock: float, min_stock: float) -> dict[str, Any]:
    if current_stock < 0:
        status, reliability = "minus", "Perlu diverifikasi"
    elif current_stock <= min_stock:
        status, reliability = "menipis", "Terverifikasi"
    else:
        status, reliability = "aman", "Terverifikasi"
    return {
        "sku_id": sku,
        "name": name,
        "category": cat,
        "current_stock": current_stock,
        "min_stock": min_stock,
        "status": status,
        "stock_reliability": reliability,
    }


MOCK_PRODUCTS: list[dict[str, Any]] = [
    _mock_product(sku, name, cat, cur, mn) for sku, name, cat, _, _, _, _, _, _, _, cur, mn in _SEED_ITEMS
]

MOCK_FORECAST_DEFAULTS: list[dict[str, Any]] = [
    {
        "sku_id": sku,
        "item_name": name,
        "category": cat,
        "tier": tier,
        "demand_class": dcls,
        "forecast_7d": fc7,
        "status": "ok",
        "sold_days_56": sd56,
        "qty_56": q56,
        "max_weekly_qty_8w": mw8,
        "last_sale_date": lsd,
    }
    for sku, name, cat, tier, dcls, fc7, sd56, q56, mw8, lsd, _, _ in _SEED_ITEMS
]


def query_mock_products(
    query: str | None = None,
    category: str | None = None,
    stock_status: str | None = None,
    limit: int = 15,
) -> dict[str, Any]:
    """Filter synthetic mock product/stock rows for local testing before backend integration."""
    rows = MOCK_PRODUCTS
    if query and query.strip():
        needle = query.strip().lower()
        rows = [r for r in rows if needle in r["sku_id"].lower() or needle in r["name"].lower()]
    if category and category.strip():
        cat = category.strip().lower()
        rows = [r for r in rows if r["category"].lower() == cat]
    if stock_status and stock_status.strip():
        st = stock_status.strip().lower()
        rows = [r for r in rows if r["status"].lower() == st]
    return {
        "is_mock": True,
        "note": "Memakai data stok simulasi sementara sebelum API inventaris terhubung.",
        "total_matching": len(rows),
        "items": rows[:limit],
    }


def synthetic_stock_for_sku(sku_id: str, forecast_7d: float | None, idx: int) -> tuple[float, str]:
    """Return matching mock stock or deterministic synthetic stock when testing without backend API."""
    mock_match = next((m for m in MOCK_PRODUCTS if m["sku_id"] == sku_id), None)
    if mock_match:
        return float(mock_match["current_stock"]), str(mock_match["stock_reliability"])

    base = float(forecast_7d or 20.0)
    pattern = idx % 5
    if pattern == 0:
        return round(base * 0.1, 1), "Terverifikasi"
    if pattern == 1:
        return round(base * 0.5, 1), "Terverifikasi"
    if pattern == 2:
        return -1.0, "Perlu diverifikasi"
    if pattern == 3:
        return round(base * 0.8, 1), "Terverifikasi"
    return round(base * 2.5, 1), "Terverifikasi"


def default_mock_origin() -> date:
    return date(2026, 12, 1)


def build_mock_restock_inputs(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build restock input payloads using synthetic stocks when backend API is unconfigured."""
    inputs: list[dict[str, Any]] = []
    for idx, c in enumerate(candidates):
        sku = str(c["sku_id"])
        cur_stock, reliability = synthetic_stock_for_sku(sku, c.get("forecast_7d"), idx)
        inputs.append({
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
    return inputs
