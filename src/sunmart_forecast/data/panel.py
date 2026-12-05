"""Panel penjualan harian per SKU dalam satuan terkecil (QTY x KONVERSI).

Satu baris = satu SKU di satu hari. Hari tanpa penjualan: qty_total = 0.
Sumber permintaan: Transaksi_Penjualan_Clean.xlsx. Mutasi hanya untuk rekonsiliasi.

Keputusan dari notebook 01 (bukti ada di docs/decisions.md):
- Retur (TIPETRANSAKSI == RETUR JUAL) dikeluarkan dari target.
- Satuan = QTY x KONVERSI (cocok 100% dengan QTYKELUAR mutasi).
- Awalan PJ vs KSR dipisah sebagai qty_pj / qty_ksr. PJ DIDUGA grosir (asumsi tim, belum terkonfirmasi).
- Harga per satuan terkecil di kemasan besar ~5% lebih murah, jadi fitur harga memakai unit_price
  (harga satuan KONVERSI=1), bukan rata-rata tertimbang.

Skema kolom panel:
- sku_id         : kode unik SKU (dari KODEITEM)
- date           : tanggal transaksi (dari TANGGAL, penuh tanpa hari bolong)
- qty_total      : total unit terjual dalam satuan terkecil (qty_ksr + qty_pj)
- qty_ksr        : unit terjual melalui kanal KSR (kasir)
- qty_pj         : unit terjual melalui kanal PJ (diduga grosir)
- trx_count      : jumlah transaksi unik (NOTRANSAKSI) pada hari tersebut
- unit_price     : harga acuan per satuan terkecil (NaN pada hari tanpa transaksi)
- discount_ratio : proporsi baris transaksi berdiskon pada hari tersebut (0..1, NaN jika tanpa transaksi)
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

RETURN_TYPE = "RETUR JUAL"
PJ_PREFIX = "PJ"
REQUIRED_COLS = [
    "NOTRANSAKSI",
    "TANGGAL",
    "KODEITEM",
    "QTY",
    "KONVERSI",
    "HARGAJUAL",
    "POTONGANPERSEN",
    "TIPETRANSAKSI",
]
USE_COLS = REQUIRED_COLS + ["SATUAN"]
PANEL_COLUMNS = [
    "sku_id",
    "date",
    "qty_total",
    "qty_ksr",
    "qty_pj",
    "trx_count",
    "unit_price",
    "discount_ratio",
]


def load_transaksi(path: str | Path) -> pd.DataFrame:
    """Memuat tabel transaksi mentah dan menormalisasi kolom kunci."""
    df = pd.read_excel(path, usecols=lambda col: col in USE_COLS)
    missing_cols = [col for col in REQUIRED_COLS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Kolom wajib hilang: {missing_cols}")
    df["KODEITEM"] = df["KODEITEM"].astype(str).str.strip()
    df["TANGGAL"] = pd.to_datetime(df["TANGGAL"]).dt.normalize()
    return df


def validate_transaksi(df: pd.DataFrame, start: str, end: str) -> dict:
    """Pagar pengaman: gagal keras jika asumsi dasar data dilanggar."""
    sales_df = df[df["TIPETRANSAKSI"] != RETURN_TYPE]
    report = {
        "rows": len(df),
        "sku_count": df["KODEITEM"].nunique(),
        "date_min": df["TANGGAL"].min().date(),
        "date_max": df["TANGGAL"].max().date(),
        "qty_null": int(df["QTY"].isna().sum()),
        "qty_le_0_sales": int((sales_df["QTY"] <= 0).sum()),
        "conversion_le_0": int((df["KONVERSI"].fillna(0) <= 0).sum()),
        "days_without_trx": int(len(pd.date_range(start, end).difference(df["TANGGAL"].unique()))),
    }
    assert report["qty_null"] == 0, "QTY kosong"
    assert report["qty_le_0_sales"] == 0, "Ada QTY <= 0 pada penjualan"
    assert report["conversion_le_0"] == 0, "KONVERSI <= 0"
    assert df["TANGGAL"].min() >= pd.Timestamp(start) and df["TANGGAL"].max() <= pd.Timestamp(end), (
        "Ada tanggal di luar periode"
    )
    return report


def build_panel(
    df: pd.DataFrame,
    start: str,
    end: str,
    retur: str = RETURN_TYPE,
    awalan_pj: str = PJ_PREFIX,
) -> pd.DataFrame:
    """Mengubah transaksi menjadi panel harian lengkap (sku_id x date)."""
    sales_df = df[df["TIPETRANSAKSI"] != retur].copy()
    sales_df["sku_id"] = sales_df["KODEITEM"]
    sales_df["date"] = sales_df["TANGGAL"]
    sales_df["qty_base"] = sales_df["QTY"] * sales_df["KONVERSI"]
    is_pj = sales_df["NOTRANSAKSI"].astype(str).str.startswith(awalan_pj)
    sales_df["qty_pj"] = np.where(is_pj, sales_df["qty_base"], 0.0)
    sales_df["unit_price_all"] = sales_df["HARGAJUAL"] / sales_df["KONVERSI"]
    sales_df["unit_price_base"] = np.where(sales_df["KONVERSI"] == 1, sales_df["HARGAJUAL"], np.nan)
    sales_df["is_discounted"] = (sales_df["POTONGANPERSEN"].fillna(0) > 0).astype(float)

    daily_sales = sales_df.groupby(["sku_id", "date"], as_index=False).agg(
        qty_total=("qty_base", "sum"),
        qty_pj=("qty_pj", "sum"),
        trx_count=("NOTRANSAKSI", "nunique"),
        unit_price_base=("unit_price_base", "median"),
        unit_price_all=("unit_price_all", "median"),
        discount_ratio=("is_discounted", "mean"),
    )
    daily_sales["qty_ksr"] = daily_sales["qty_total"] - daily_sales["qty_pj"]
    daily_sales["unit_price"] = daily_sales["unit_price_base"].fillna(daily_sales["unit_price_all"])
    daily_sales = daily_sales.drop(columns=["unit_price_base", "unit_price_all"])

    all_dates = pd.date_range(start, end, freq="D")
    all_skus = np.sort(daily_sales["sku_id"].unique())
    full_grid = pd.MultiIndex.from_product([all_skus, all_dates], names=["sku_id", "date"]).to_frame(index=False)

    panel = full_grid.merge(daily_sales, on=["sku_id", "date"], how="left")
    for qty_col in ["qty_total", "qty_ksr", "qty_pj"]:
        panel[qty_col] = panel[qty_col].fillna(0.0)
    panel["trx_count"] = panel["trx_count"].fillna(0).astype("int64")

    return panel[PANEL_COLUMNS].sort_values(["sku_id", "date"]).reset_index(drop=True)


def reconcile_with_mutasi(panel: pd.DataFrame, mutasi: pd.DataFrame) -> pd.DataFrame:
    """Merekonsiliasi total penjualan harian panel terhadap mutasi stok keluar."""
    mutasi_sales = mutasi[mutasi["TIPETRANSAKSI"] == "PENJUALAN"].copy()
    mutasi_sales["date"] = pd.to_datetime(mutasi_sales["TANGGAL"]).dt.normalize()
    panel_daily = panel.groupby("date")["qty_total"].sum().rename("panel_qty")
    mutasi_daily = mutasi_sales.groupby("date")["QTYKELUAR"].sum().rename("mutasi_qty")
    reconciled = pd.concat([panel_daily, mutasi_daily], axis=1).fillna(0)
    reconciled["diff_qty"] = reconciled["panel_qty"] - reconciled["mutasi_qty"]
    return reconciled


def save_panel(panel: pd.DataFrame, path: str | Path) -> None:
    """Menyimpan panel harian ke file CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(path, index=False)


def load_panel(path: str | Path) -> pd.DataFrame:
    """Memuat panel harian dari file CSV dengan tipe kolom konsisten."""
    return pd.read_csv(path, dtype={"sku_id": str}, parse_dates=["date"])
