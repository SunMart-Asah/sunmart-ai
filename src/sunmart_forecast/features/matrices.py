"""Representasi matriks bersama (n_skus x n_days) dari panel penjualan harian.

Dipakai bersama oleh baselines, XGBoost, dan model lain (mis. GRU) agar sumber data
dan aturan kausal (tidak melihat masa depan) tetap seragam.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class Matrices:
    """Representasi matriks (n_skus, n_days) untuk ekstraksi fitur cepat."""

    sku_ids: np.ndarray         # (S,)
    dates: pd.DatetimeIndex     # (D,)
    qty_total: np.ndarray       # qty_total (S, D)
    qty_pj: np.ndarray          # qty_pj (S, D)
    unit_price: np.ndarray      # unit_price dengan forward-fill kausal (S, D)
    discount_ratio: np.ndarray  # discount_ratio (NaN pada hari tanpa penjualan) (S, D)


def to_matrices(panel: pd.DataFrame, sku_ids=None) -> Matrices:
    """Mengubah DataFrame panel menjadi kumpulan matriks (n_skus x n_days)."""
    filtered = panel if sku_ids is None else panel[panel["sku_id"].isin(set(sku_ids))]
    filtered = filtered.sort_values(["sku_id", "date"])
    unique_skus = filtered["sku_id"].unique()
    dates = pd.DatetimeIndex(np.sort(filtered["date"].unique()))
    n_skus, n_days = len(unique_skus), len(dates)
    assert len(filtered) == n_skus * n_days, "Panel harus berbentuk grid lengkap sku_id x date"

    def to_matrix(col: str) -> np.ndarray:
        return filtered[col].to_numpy(dtype=float).reshape(n_skus, n_days)

    unit_price_causal = pd.DataFrame(to_matrix("unit_price")).ffill(axis=1).to_numpy()
    return Matrices(
        sku_ids=unique_skus,
        dates=dates,
        qty_total=to_matrix("qty_total"),
        qty_pj=to_matrix("qty_pj"),
        unit_price=unit_price_causal,
        discount_ratio=to_matrix("discount_ratio"),
    )
