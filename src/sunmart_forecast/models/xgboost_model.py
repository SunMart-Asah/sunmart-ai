"""XGBoost global dengan objektif Tweedie (kandidat utama). Gaya notebook: fungsi biasa.

Cara pakai:
- backtest : xgboost(train, test, window, normalize=..., power=..., seed=..., xgb_params=...) -> satu angka per baris `test`
- produksi : trained = train_xgboost(train, ...)  lalu  predict_xgboost(trained, rows)
- simpan   : save_xgboost(trained, folder)  dan  load_xgboost(folder)

Setelan default sudah dibekukan dari hasil validasi (`7–28 Sep`, 3 seed):
`normalize=True`, `power=1.1`, `XGB_PARAMS` dengan `colsample_bytree=1.0`.

Normalisasi (normalize=True), langkah demi langkah:
1. level SKU = rata-rata jualan per minggu dalam 56 hari = qty_sum_56 / 8 (paling kecil 1/8 supaya tidak dibagi 0)
2. fitur qty dan target dibagi level -> model belajar "berapa kali minggu biasa", pola yang sama untuk SKU kecil dan besar
3. fitur tambahan log_level = log(1 + level) -> model tetap tahu besar SKU-nya
4. bobot sampel = level -> SKU besar tetap lebih berpengaruh saat latih
5. ramalan model dikali level -> kembali ke satuan unit

power (tweedie_variance_power, 1 < p < 2): makin kecil, ramalan makin tidak "pelit" (bias membaik), WAPE sedikit naik.
"""
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from sunmart_forecast.features.build import FEATURES, QTY_FEATURES

WEEKS_IN_WINDOW = 8     # 56 hari = 8 minggu
MIN_LEVEL = 1 / 8       # lantai level untuk SKU yang hampir tidak laku

XGB_PARAMS = {
    "objective": "reg:tweedie",
    "n_estimators": 300,
    "learning_rate": 0.05,
    "max_depth": 6,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 1.0,
    "tree_method": "hist",
    "n_jobs": -1,
}


def sku_level(rows):
    """Level SKU = rata-rata jualan per minggu dalam 56 hari terakhir (array, satu nilai per baris)."""
    return np.maximum(rows["qty_sum_56"].to_numpy(dtype=float) / WEEKS_IN_WINDOW, MIN_LEVEL)


def make_X(rows, features, normalize):
    """Tabel fitur untuk model. Urutan kolom = urutan `features` (penting: hasil XGBoost bergantung urutan kolom)."""
    X = rows[list(features)].copy()
    if normalize:
        level = sku_level(rows)
        for col in QTY_FEATURES:
            if col in X.columns:
                X[col] = X[col] / level
        X["log_level"] = np.log1p(level)
    return X


def train_xgboost(train, features=FEATURES, normalize=True, power=1.1, seed=42, xgb_params=None):
    """Latih model dari tabel latih (kolom fitur + target). Mengembalikan dict berisi model dan setelannya."""
    X = make_X(train, features, normalize)
    y = train["target"].to_numpy(dtype=float)
    assert (y >= 0).all(), "Tweedie butuh target tidak negatif"
    weight = None
    if normalize:
        level = sku_level(train)
        y = y / level
        weight = level

    params = {
        **XGB_PARAMS,
        **(xgb_params or {}),
        "tweedie_variance_power": power,
        "random_state": seed,
    }
    model = xgb.XGBRegressor(**params)
    model.fit(X, y, sample_weight=weight)
    return {"model": model, "features": list(features), "normalize": normalize, "params": params}


def predict_xgboost(trained, rows):
    """Ramalan total 7 hari per baris `rows`, dalam satuan unit dan tidak negatif."""
    X = make_X(rows, trained["features"], trained["normalize"])
    pred = trained["model"].predict(X).astype(float)
    if trained["normalize"]:
        pred = pred * sku_level(rows)
    return np.clip(pred, 0, None)


def xgboost(train, test, window, features=FEATURES, normalize=True, power=1.1, seed=42, xgb_params=None):
    """Latih lalu ramal dalam satu langkah (dipakai backtest). `window` tidak dipakai: fitur sudah ada di tabel."""
    trained = train_xgboost(
        train,
        features=features,
        normalize=normalize,
        power=power,
        seed=seed,
        xgb_params=xgb_params,
    )
    return predict_xgboost(trained, test)


def save_xgboost(trained, folder, info=None):
    """Simpan model (model.json) + setelan (metadata.json). `info` = catatan tambahan, mis. rentang tanggal latih."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    trained["model"].save_model(folder / "model.json")
    metadata = {
        "features": trained["features"],
        "normalize": trained["normalize"],
        "params": trained["params"],
        "xgboost_version": xgb.__version__,
        **(info or {}),
    }
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")


def load_xgboost(folder):
    """Kebalikan save_xgboost: mengembalikan dict yang sama dengan hasil train_xgboost."""
    folder = Path(folder)
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    model = xgb.XGBRegressor()
    model.load_model(folder / "model.json")
    return {"model": model, "features": metadata["features"], "normalize": metadata["normalize"],
            "params": metadata["params"]}
