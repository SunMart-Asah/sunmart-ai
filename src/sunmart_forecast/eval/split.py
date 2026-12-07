"""Pembagian waktu: tanggal uji dan pemisahan baris latih/uji. Gaya notebook: fungsi biasa.

Aturan anti-bocor ada di sini, di satu tempat: untuk tanggal uji T hanya baris dengan
forecast_date <= T - 7 hari yang boleh dipakai melatih (jawabannya sudah selesai sebelum T).
"""
import pandas as pd

from sunmart_forecast.features.build import DAY


def get_test_dates(cfg, split):
    """Tanggal uji mingguan dari config: split = 'validation' atau 'test'."""
    ev = cfg["evaluasi"]
    key = "validasi" if split == "validation" else "test"
    return list(pd.date_range(ev[f"{key}_origin_pertama"], ev[f"{key}_origin_terakhir"], freq=f"{ev['langkah_hari']}D"))


def split_train_test(table, test_date, horizon):
    """Pisahkan tabel untuk satu tanggal uji. Mengembalikan (train, test, target).

    train  = baris latih (forecast_date <= test_date - horizon hari), lengkap dengan kolom target
    test   = baris yang diramal pada test_date, TANPA kolom target (model tidak bisa melihat jawabannya)
    target = jawaban benar untuk baris test (dipakai backtest untuk menilai)
    """
    train = table[table["forecast_date"] <= test_date - horizon * DAY]
    test_rows = table[table["forecast_date"] == test_date]
    assert len(test_rows) > 0, f"Tabel tidak punya baris untuk {test_date.date()}"
    assert train["forecast_date"].max() + horizon * DAY <= test_date, "BOCOR: target latih melewati tanggal uji"
    return train, test_rows.drop(columns="target"), test_rows["target"].to_numpy()
