"""Tabel fitur untuk model forecasting. Gaya notebook: fungsi biasa + pandas.

Alur:
    load_wide        -> tabel lebar (baris = SKU, kolom = tanggal, isi = qty terjual)
    get_window       -> 56 hari SEBELUM tanggal ramal
    make_features    -> 14 fitur per SKU, hanya dari window itu
    make_rows        -> fitur + tier + target (jawaban 7 hari) untuk satu tanggal ramal
    build_table      -> semua tanggal ramal digabung jadi satu tabel besar

Anti-bocor: fitur hanya dari window sebelum tanggal ramal. Yang memilih baris latih adalah backtest:
untuk tanggal uji T hanya baris dengan forecast_date <= T - 7 hari (jawabannya sudah selesai sebelum T).
"""
import numpy as np
import pandas as pd

from sunmart_forecast.data.panel import load_panel

DAY = pd.Timedelta(days=1)

# Urutan kolom dikunci (urutan memengaruhi pemilihan kolom acak XGBoost)
FEATURES = (
    [f"qty_sum_{n}" for n in (7, 14, 28, 56)]
    + [f"sold_days_{n}" for n in (7, 14, 28, 56)] + ["days_since_last_sale"]
    + ["mean_qty_when_sold", "max_weekly_qty_8w", "std_weekly_qty_8w", "ratio_7_28"]
    + ["payday_days_in_horizon"]
)
# Fitur berskala "unit" (dibagi level SKU saat normalisasi, lihat models/xgboost_model.py)
QTY_FEATURES = ["qty_sum_7", "qty_sum_14", "qty_sum_28", "qty_sum_56",
                "mean_qty_when_sold", "max_weekly_qty_8w", "std_weekly_qty_8w"]


def load_wide(path):
    """Panel harian (CSV) -> tabel lebar: 1 baris = 1 SKU, 1 kolom = 1 tanggal, isi = qty_total."""
    panel = load_panel(path)                         # CSV panel dengan tipe kolom yang benar (data/panel.py)
    wide = panel.pivot(index="sku_id", columns="date", values="qty_total")
    assert not wide.isna().any().any(), "Panel harus grid lengkap SKU x tanggal"
    return wide


def get_window(wide, forecast_date, lookback):
    """Tepat `lookback` hari SEBELUM forecast_date (hari forecast_date sendiri tidak ikut)."""
    window = wide.loc[:, forecast_date - lookback * DAY : forecast_date - DAY]
    assert window.shape[1] == lookback, f"Riwayat sebelum {forecast_date.date()} kurang dari {lookback} hari"
    return window


def make_features(window, forecast_date, horizon):
    """14 fitur per SKU. `window` = SKU x 56 hari sebelum forecast_date (kolom terakhir = kemarin)."""
    n_days = window.shape[1]
    assert n_days == 56, "Fitur v1 dirancang untuk riwayat tepat 56 hari"
    f = pd.DataFrame(index=window.index)

    # Tingkat dan frekuensi: jumlah qty dan jumlah hari laku di N hari terakhir
    for n in (7, 14, 28, 56):
        last_n = window.iloc[:, -n:]                 # N kolom paling kanan = N hari paling dekat
        f[f"qty_sum_{n}"] = last_n.sum(axis=1)
        f[f"sold_days_{n}"] = (last_n > 0).sum(axis=1)

    # Sudah berapa hari sejak terakhir laku (0 = kemarin; 56 = tidak laku sama sekali)
    sold = window.to_numpy() > 0
    f["days_since_last_sale"] = np.where(sold.any(axis=1), sold[:, ::-1].argmax(axis=1), n_days)

    # Bentuk: total per minggu (8 minggu; minggu ke-7 = minggu terakhir)
    weekly = window.T.groupby(np.arange(n_days) // 7).sum().T
    f["mean_qty_when_sold"] = (f["qty_sum_56"] / f["sold_days_56"].replace(0, np.nan)).fillna(0)
    f["max_weekly_qty_8w"] = weekly.max(axis=1)
    f["std_weekly_qty_8w"] = weekly.std(axis=1, ddof=0)
    f["ratio_7_28"] = (f["qty_sum_7"] / (f["qty_sum_28"] / 4).replace(0, np.nan)).fillna(0)

    # Kalender: berapa dari `horizon` hari ke depan jatuh di jendela gajian (tanggal 25-5)
    next_days = pd.date_range(forecast_date, periods=horizon)
    f["payday_days_in_horizon"] = int(((next_days.day >= 25) | (next_days.day <= 5)).sum())
    return f[FEATURES]


def tier_of(sold_days_56, a_min, b_min):
    """Tier dari jumlah hari laku dalam 56 hari: A >= a_min, B >= b_min, selain itu C."""
    return np.where(sold_days_56 >= a_min, "A", np.where(sold_days_56 >= b_min, "B", "C"))


def demand_class(window):
    """Jenis permintaan (Syntetos-Boylan) dari window: smooth / intermittent / erratic / lumpy.

    ADI = rata-rata jarak antar hari laku (makin besar makin jarang laku).
    CV2 = seberapa besar ukuran penjualan bervariasi saat laku. Kurang dari 2 hari laku = insufficient_data.
    """
    sold_days = (window > 0).sum(axis=1)
    adi = window.shape[1] / sold_days.clip(lower=1)
    nonzero = window.where(window > 0)               # hari tanpa penjualan jadi NaN (diabaikan)
    cv2 = (nonzero.std(axis=1, ddof=1) / nonzero.mean(axis=1)) ** 2
    result = np.select(
        [(adi < 1.32) & (cv2 < 0.49), (adi >= 1.32) & (cv2 < 0.49), (adi < 1.32) & (cv2 >= 0.49)],
        ["smooth", "intermittent", "erratic"],
        default="lumpy",
    )
    return pd.Series(np.where(sold_days >= 2, result, "insufficient_data"), index=window.index)


def make_rows(wide, forecast_date, cfg, with_target=True):
    """Satu "kartu soal" per SKU untuk satu tanggal ramal: fitur + tier + (target). Tier C dibuang."""
    lookback, horizon = cfg["jendela_riwayat_hari"], cfg["horizon_hari"]
    tier_cfg = cfg["tier_sku_56_hari"]
    window = get_window(wide, forecast_date, lookback)

    rows = make_features(window, forecast_date, horizon)
    rows["tier"] = tier_of(rows["sold_days_56"], tier_cfg["a_min_hari_terjual"], tier_cfg["b_min_hari_terjual"])
    rows["demand_class"] = demand_class(window)
    if with_target:
        last_day = forecast_date + (horizon - 1) * DAY
        assert last_day <= wide.columns[-1], f"Target {forecast_date.date()} melewati data terakhir"
        rows["target"] = wide.loc[:, forecast_date:last_day].sum(axis=1)   # total 7 hari ke depan
    rows["forecast_date"] = forecast_date
    return rows[rows["tier"] != "C"]


def build_table(wide, first_date, last_date, cfg):
    """Gabungkan semua tanggal ramal first_date..last_date (harian) jadi satu tabel; sku_id jadi kolom."""
    dates = pd.date_range(first_date, last_date)
    return pd.concat([make_rows(wide, d, cfg) for d in dates]).reset_index()
