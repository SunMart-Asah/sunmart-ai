"""Metrik evaluasi seragam untuk semua model (baseline maupun ML)."""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-9


def wape(y_true, y_pred) -> float:
    """Weighted Absolute Percentage Error, tahan terhadap nilai aktual nol."""
    actual = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    return float(np.abs(actual - pred).sum() / max(actual.sum(), EPS))


def bias(y_true, y_pred) -> float:
    """(jumlah prediksi - jumlah aktual) / jumlah aktual. Negatif berarti under-forecast."""
    actual = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    return float((pred.sum() - actual.sum()) / max(actual.sum(), EPS))


def mae(y_true, y_pred) -> float:
    """Mean Absolute Error."""
    actual = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    return float(np.abs(actual - pred).mean())


def mse(y_true, y_pred) -> float:
    """Mean Squared Error."""
    actual = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    return float(((actual - pred) ** 2).mean())


def summarize(
    df: pd.DataFrame,
    group_cols: list[str],
    target_col: str = "target_qty",
    pred_col: str = "pred_qty",
) -> pd.DataFrame:
    """Mengembalikan ringkasan n_samples, WAPE, MAE, MSE, dan bias per kelompok."""
    rows = []
    for key, group_df in df.groupby(group_cols, observed=True):
        key_tuple = key if isinstance(key, tuple) else (key,)
        actual = group_df[target_col]
        pred = group_df[pred_col]
        rows.append({
            **dict(zip(group_cols, key_tuple)),
            "n_samples": len(group_df),
            "wape": wape(actual, pred),
            "mae": mae(actual, pred),
            "mse": mse(actual, pred),
            "bias": bias(actual, pred),
        })
    return pd.DataFrame(rows)
