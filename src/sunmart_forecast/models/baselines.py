"""Model patokan (baseline): memakai hanya data < origin_idx untuk horizon_days ke depan."""
from __future__ import annotations

import numpy as np
from sunmart_forecast.features.matrices import Matrices


def naive7(matrices: Matrices, origin_idx: int, horizon_days: int = 7) -> np.ndarray:
    """Seasonal naive 7-harian: total penjualan 7 hari terakhir diskalakan ke horizon_days."""
    return matrices.qty_total[:, origin_idx - 7:origin_idx].sum(axis=1) * (horizon_days / 7)


def moving_average(
    matrices: Matrices,
    origin_idx: int,
    window_days: int,
    horizon_days: int = 7,
) -> np.ndarray:
    """Rata-rata penjualan harian window_days terakhir dikali horizon_days."""
    effective_window = min(window_days, origin_idx)
    return matrices.qty_total[:, origin_idx - effective_window:origin_idx].sum(axis=1) / effective_window * horizon_days


def tsb(
    matrices: Matrices,
    origin_idx: int,
    horizon_days: int = 7,
    alpha_p: float = 0.1,
    alpha_z: float = 0.1,
    init_days: int = 28,
) -> np.ndarray:
    """Teunter-Syntetos-Babai: perkiraan harian = peluang laku x ukuran rata-rata saat laku."""
    qty_history = matrices.qty_total[:, :origin_idx]
    sold_indicator = (qty_history > 0).astype(float)
    sale_prob = sold_indicator[:, :init_days].mean(axis=1)
    seen_sale = (qty_history[:, :init_days] > 0).any(axis=1)
    init_sold_days = np.maximum((qty_history[:, :init_days] > 0).sum(axis=1), 1)
    sale_size = np.where(seen_sale, qty_history[:, :init_days].sum(axis=1) / init_sold_days, 0.0)

    for day_idx in range(init_days, origin_idx):
        sale_prob = sale_prob + alpha_p * (sold_indicator[:, day_idx] - sale_prob)
        sold_today = sold_indicator[:, day_idx] > 0
        sale_size = np.where(
            sold_today & ~seen_sale,
            qty_history[:, day_idx],
            np.where(sold_today, sale_size + alpha_z * (qty_history[:, day_idx] - sale_size), sale_size),
        )
        seen_sale = seen_sale | sold_today

    return sale_prob * sale_size * horizon_days
