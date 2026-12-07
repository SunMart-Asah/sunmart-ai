"""Backtest: menilai semua model dengan satu cara yang sama. Gaya notebook: satu loop biasa.

Setiap model = satu fungsi predict(train, test, window) yang mengembalikan satu angka per baris `test`.
Untuk setiap tanggal uji T (pembagiannya ada di eval/split.py::split_train_test, lengkap dengan assert anti-bocor):
- train  = baris tabel dengan forecast_date <= T - 7 hari (jawabannya sudah selesai sebelum T)
- test   = baris dengan forecast_date == T, TANPA kolom target (model tidak bisa melihat jawabannya)
- window = 56 hari mentah sebelum T untuk SKU di `test` (urutan baris sama dengan `test`)
"""
import numpy as np
import pandas as pd

from sunmart_forecast.eval.split import split_train_test
from sunmart_forecast.features.build import DAY

RESULT_COLUMNS = ["split", "model", "forecast_date", "sku_id", "tier", "demand_class", "target", "pred"]


def check_prediction(pred, n_rows, name):
    """Berhenti jika bentuk salah, ada NaN/inf, atau ada nilai negatif."""
    pred = np.asarray(pred, dtype=float)
    if pred.shape != (n_rows,):
        raise ValueError(f"{name}: bentuk prediksi {pred.shape}, seharusnya ({n_rows},)")
    if not np.isfinite(pred).all():
        raise ValueError(f"{name}: prediksi mengandung NaN/inf")
    if (pred < 0).any():
        raise ValueError(f"{name}: prediksi negatif")
    return pred


def run_backtest(predictors, table, wide, test_dates, cfg, split_name):
    """predictors = {nama: fungsi(train, test, window)}. Mengembalikan tabel RESULT_COLUMNS."""
    lookback, horizon = cfg["jendela_riwayat_hari"], cfg["horizon_hari"]
    frames = []
    for test_date in test_dates:
        train, test, target = split_train_test(table, test_date, horizon)     # anti-bocor ada di split.py
        window = wide.loc[test["sku_id"], test_date - lookback * DAY : test_date - DAY]
        assert window.shape[1] == lookback

        for name, predict in predictors.items():
            pred = check_prediction(predict(train, test, window), len(test), name)
            frames.append(pd.DataFrame({
                "split": split_name, "model": name, "forecast_date": test_date,
                "sku_id": test["sku_id"].to_numpy(), "tier": test["tier"].to_numpy(),
                "demand_class": test["demand_class"].to_numpy(),
                "target": target, "pred": pred,
            }))
    return pd.concat(frames, ignore_index=True)[RESULT_COLUMNS]
