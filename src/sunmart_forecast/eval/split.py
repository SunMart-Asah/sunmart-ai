"""Pembagian waktu (keputusan #6 notebook 02): rolling-origin mingguan, jendela latih memanjang."""
from __future__ import annotations

import numpy as np
import pandas as pd


def get_date_index(dates: pd.DatetimeIndex, target_date) -> int:
    """Mengembalikan indeks posisi integer untuk tanggal tertentu."""
    return int(dates.get_loc(pd.Timestamp(target_date)))


def get_test_origins(
    dates: pd.DatetimeIndex,
    first_date: str,
    last_date: str,
    step_days: int = 7,
) -> list[int]:
    """Daftar indeks origin uji dari first_date hingga last_date per step_days."""
    start_idx = get_date_index(dates, first_date)
    end_idx = get_date_index(dates, last_date)
    return list(range(start_idx, end_idx + 1, step_days))


def get_train_origins(test_origin_idx: int, horizon_days: int, min_history_days: int) -> range:
    """Origin latih yang targetnya selesai sebelum test_origin_idx (origin + horizon <= test_origin)."""
    return range(min_history_days, test_origin_idx - horizon_days + 1)


def compute_tiers_from_train(
    qty_matrix: np.ndarray,
    train_end_idx: int,
    a_min_days: int,
    b_min_days: int,
) -> np.ndarray:
    """Menentukan tier SKU (A/B/C) HANYA dari hari < train_end_idx agar bebas bocoran."""
    sold_days = (qty_matrix[:, :train_end_idx] > 0).sum(axis=1)
    return np.where(sold_days >= a_min_days, "A", np.where(sold_days >= b_min_days, "B", "C"))


def compute_classes_from_train(qty_matrix: np.ndarray, train_end_idx: int) -> np.ndarray:
    """Kelas permintaan Syntetos-Boylan (smooth/intermittent/erratic/lumpy) dari data latih saja."""
    train_qty = qty_matrix[:, :train_end_idx]
    sold_day_count = (train_qty > 0).sum(axis=1)
    adi = train_end_idx / np.maximum(sold_day_count, 1)
    nonzero_qty = np.where(train_qty > 0, train_qty, np.nan)
    mean_qty = np.nanmean(nonzero_qty, axis=1)
    std_qty = np.nanstd(nonzero_qty, axis=1, ddof=1)
    cv2 = (std_qty / mean_qty) ** 2
    demand_class = np.select(
        [
            (adi < 1.32) & (cv2 < 0.49),
            (adi >= 1.32) & (cv2 < 0.49),
            (adi < 1.32) & (cv2 >= 0.49),
        ],
        ["smooth", "intermittent", "erratic"],
        default="lumpy",
    )
    return np.where(sold_day_count >= 2, demand_class, "insufficient_data")
