"""Model patokan (baseline). Gaya notebook: satu fungsi per baseline.

Semua baseline punya tanda tangan yang sama dengan model lain di backtest:
    fungsi(train, test, window, ...) -> satu angka per baris `test`
- window = SKU x 56 hari sebelum tanggal uji (baris sama urutannya dengan `test`); hanya itu yang dilihat baseline.
- train dan test tidak dipakai (baseline tidak belajar), tetapi tetap diterima agar tanda tangannya seragam.
Parameter tambahan diberikan lewat functools.partial, mis. partial(moving_average, days=28).
"""
import numpy as np


def naive7(train, test, window, horizon=7):
    """Sama dengan 7 hari terakhir: total 7 hari terakhir diskalakan ke horizon."""
    return window.iloc[:, -7:].sum(axis=1).to_numpy() * (horizon / 7)


def moving_average(train, test, window, days=56, horizon=7):
    """Rata-rata penjualan harian `days` hari terakhir x horizon."""
    return window.iloc[:, -days:].sum(axis=1).to_numpy() / days * horizon


def tsb(train, test, window, alpha_p=0.1, alpha_z=0.1, init_days=28, horizon=7):
    """Teunter-Syntetos-Babai: perkiraan harian = peluang laku x ukuran rata-rata saat laku."""
    qty = window.to_numpy()
    sold_indicator = (qty > 0).astype(float)
    sale_prob = sold_indicator[:, :init_days].mean(axis=1)
    seen_sale = (qty[:, :init_days] > 0).any(axis=1)
    init_sold_days = np.maximum((qty[:, :init_days] > 0).sum(axis=1), 1)
    sale_size = np.where(seen_sale, qty[:, :init_days].sum(axis=1) / init_sold_days, 0.0)

    for day in range(init_days, qty.shape[1]):
        sale_prob = sale_prob + alpha_p * (sold_indicator[:, day] - sale_prob)
        sold_today = sold_indicator[:, day] > 0
        sale_size = np.where(
            sold_today & ~seen_sale,
            qty[:, day],
            np.where(sold_today, sale_size + alpha_z * (qty[:, day] - sale_size), sale_size),
        )
        seen_sale = seen_sale | sold_today

    return sale_prob * sale_size * horizon


def weekly_totals(window, n_weeks=8):
    """Total per minggu dari n_weeks x 7 hari terakhir -> array (SKU, n_weeks); kolom terakhir = minggu terakhir."""
    recent = window.iloc[:, -n_weeks * 7:]
    return recent.T.groupby(np.arange(n_weeks * 7) // 7).sum().T.to_numpy()


def adida(train, test, window, alpha=0.2, n_weeks=8, horizon=7):
    """ADIDA: total mingguan, lalu simple exponential smoothing pada deret mingguan."""
    weekly = weekly_totals(window, n_weeks)
    level = weekly[:, 0].astype(float)
    for week in range(1, weekly.shape[1]):
        level = level + alpha * (weekly[:, week] - level)
    return level * (horizon / 7)


def weekly_median(train, test, window, n_weeks=8, horizon=7):
    """Median total mingguan n_weeks terakhir. Patokan untuk melihat seberapa WAPE 'menghadiahi' ramalan rendah."""
    return np.median(weekly_totals(window, n_weeks), axis=1) * (horizon / 7)


def zero(train, test, window):
    """Selalu 0. WAPE-nya 1,0 secara definisi; patokan 'tidak menebak'."""
    return np.zeros(len(test))
