"""MLP berbasis TensorFlow/Keras (arsitektur sejajar dengan ``mlp_model.py``).

Gaya kode: fungsi biasa + ``keras.Sequential`` + ``model.fit()``.
Antarmuka backtest seragam: ``tf_mlp(train, test, window, ...) -> array 1D``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from sunmart_forecast.features.build import FEATURES, QTY_FEATURES
from sunmart_forecast.models.xgboost_model import sku_level


def prepare_features(rows: pd.DataFrame, features: list[str], normalize: bool) -> pd.DataFrame:
    """Siapkan fitur tabular: opsional bagi level SKU + log1p untuk fitur non-negatif."""
    X = rows[list(features)].copy()
    if normalize:
        level = sku_level(rows)
        for col in QTY_FEATURES:
            if col in X.columns:
                X[col] = X[col] / level
        X["log_level"] = np.log1p(level)

    for col in X.columns:
        vals = np.nan_to_num(X[col].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        X[col] = vals if col == "log_level" else np.log1p(np.clip(vals, 0.0, None))
    return X


def split_internal_val(train: pd.DataFrame, val_frac: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """Potong ekor forecast_date terbaru dari `train` untuk validasi internal (bebas bocor)."""
    n_rows = len(train)
    if "forecast_date" in train.columns:
        dates = np.sort(train["forecast_date"].unique())
        if len(dates) >= 5:
            cutoff = dates[-max(1, int(round(len(dates) * val_frac)))]
            val_mask = (train["forecast_date"] >= cutoff).to_numpy()
            tr_idx, val_idx = np.flatnonzero(~val_mask), np.flatnonzero(val_mask)
            if len(tr_idx) > 0 and len(val_idx) > 0:
                return tr_idx, val_idx
    cut = max(1, int(round(n_rows * (1.0 - val_frac))))
    return np.arange(cut), np.arange(cut, n_rows)


def make_tweedie_loss(power: float = 1.1):
    """Tweedie deviance loss per sampel untuk target nol-berlebih dan berekor panjang."""
    if not (1.0 < power < 2.0):
        raise ValueError(f"power Tweedie harus di antara 1 dan 2, dapat {power}")

    def tweedie_loss(y_true, y_pred):
        yt = tf.reshape(tf.cast(y_true, tf.float32), (-1,))
        mu = tf.maximum(tf.reshape(tf.cast(y_pred, tf.float32), (-1,)), 1e-6)
        return -(yt * tf.pow(mu, 1.0 - power)) / (1.0 - power) + tf.pow(mu, 2.0 - power) / (2.0 - power)

    return tweedie_loss


def build_mlp_model(
    X_tr: np.ndarray,
    hidden_dims: tuple[int, ...] = (128, 64, 32),
    activation: str = "swish",
    dropout: float = 0.1,
    init_output_mean: float = 1.0,
) -> tf.keras.Model:
    """Bangun Sequential MLP dengan layer Normalization di-fit hanya pada `X_tr`."""
    norm = tf.keras.layers.Normalization()
    norm.adapt(X_tr)

    target_mean = max(float(init_output_mean), 0.1)
    init_bias = target_mean if target_mean > 20.0 else math.log(math.expm1(target_mean))

    layers: list[tf.keras.layers.Layer] = [tf.keras.Input(shape=(X_tr.shape[1],)), norm]
    for dim in hidden_dims:
        layers.append(tf.keras.layers.Dense(dim, activation=activation))
        if dropout > 0:
            layers.append(tf.keras.layers.Dropout(dropout))
    layers.append(
        tf.keras.layers.Dense(
            1,
            activation="softplus",
            bias_initializer=tf.keras.initializers.Constant(init_bias),
        )
    )
    return tf.keras.Sequential(layers)


def train_tf_mlp(
    train: pd.DataFrame,
    features: list[str] = FEATURES,
    normalize: bool = True,
    loss_name: str = "tweedie",
    power: float = 1.1,
    hidden_dims: tuple[int, ...] = (128, 64, 32),
    activation: str = "swish",
    dropout: float = 0.1,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    epochs: int = 30,
    batch_size: int = 1024,
    patience: int = 6,
    seed: int = 42,
) -> dict:
    """Latih Keras Sequential MLP dari tabel `train` dengan early stopping bebas bocor."""
    tf.keras.utils.set_random_seed(seed)
    feat_list = list(features)
    raw_df = prepare_features(train, feat_list, normalize)
    input_cols = list(raw_df.columns)
    X_all = raw_df.to_numpy(dtype=np.float32)

    y_all = train["target"].to_numpy(dtype=np.float32)
    assert (y_all >= 0).all(), "Target permintaan tidak boleh negatif"

    w_all = None
    if normalize:
        level = sku_level(train).astype(np.float32)
        y_all = y_all / level
        w_all = level

    tr_idx, val_idx = split_internal_val(train)
    X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
    w_tr = w_all[tr_idx] if w_all is not None else None

    val_data = None
    if len(val_idx) > 0:
        X_val, y_val = X_all[val_idx], y_all[val_idx]
        w_val = w_all[val_idx] if w_all is not None else None
        val_data = (X_val, y_val, w_val) if w_val is not None else (X_val, y_val)

    losses = {
        "tweedie": make_tweedie_loss(power),
        "huber": tf.keras.losses.Huber(delta=1.0),
        "mae": "mae",
    }
    if loss_name not in losses:
        raise ValueError(f"loss_name harus salah satu dari {tuple(losses)}, dapat {loss_name}")

    model = build_mlp_model(X_tr, tuple(hidden_dims), activation, dropout, float(y_tr.mean()))
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=weight_decay, clipnorm=5.0),
        loss=losses[loss_name],
    )

    callbacks = []
    if val_data is not None:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=patience,
                start_from_epoch=5,
                restore_best_weights=True,
            )
        )

    hist = model.fit(
        X_tr,
        y_tr,
        sample_weight=w_tr,
        validation_data=val_data,
        epochs=epochs,
        batch_size=min(batch_size, len(X_tr)),
        shuffle=True,
        callbacks=callbacks,
        verbose=0,
    )

    return {
        "model": model,
        "features": feat_list,
        "input_cols": input_cols,
        "normalize": normalize,
        "params": {
            "loss_name": loss_name,
            "power": power,
            "hidden_dims": list(hidden_dims),
            "activation": activation,
            "dropout": dropout,
            "lr": lr,
            "weight_decay": weight_decay,
            "epochs": epochs,
            "batch_size": batch_size,
            "patience": patience,
            "seed": seed,
        },
        "history": {k: [float(v) for v in vals] for k, vals in hist.history.items()},
    }


def predict_tf_mlp(trained: dict, rows: pd.DataFrame) -> np.ndarray:
    """Ramal total penjualan 7 hari per baris `rows`, non-negatif dalam satuan unit."""
    if len(rows) == 0:
        return np.array([], dtype=float)
    raw_df = prepare_features(rows, trained["features"], trained["normalize"])
    X = raw_df[trained["input_cols"]].to_numpy(dtype=np.float32)
    pred = trained["model"].predict(X, batch_size=4096, verbose=0).reshape(-1).astype(float)
    if trained["normalize"]:
        pred = pred * sku_level(rows)
    return np.clip(pred, 0.0, None)


def tf_mlp(train: pd.DataFrame, test: pd.DataFrame, window=None, features: list[str] = FEATURES, **kwargs) -> np.ndarray:
    """Latih lalu ramal dalam satu langkah (antarmuka seragam untuk backtest)."""
    trained = train_tf_mlp(train, features=features, **kwargs)
    return predict_tf_mlp(trained, test)


def save_tf_mlp(trained: dict, folder: str | Path, info: dict | None = None) -> None:
    """Simpan model Keras (`model.keras`) dan metadata (`metadata.json`)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    trained["model"].save(folder / "model.keras")
    metadata = {
        "features": trained["features"],
        "input_cols": trained["input_cols"],
        "normalize": trained["normalize"],
        "params": trained["params"],
        "history": trained["history"],
        "tensorflow_version": tf.__version__,
        **(info or {}),
    }
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")


def load_tf_mlp(folder: str | Path) -> dict:
    """Muat kembali model TensorFlow yang disimpan dengan `save_tf_mlp`."""
    folder = Path(folder)
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    model = tf.keras.models.load_model(folder / "model.keras", compile=False)
    return {
        "model": model,
        "features": metadata["features"],
        "input_cols": metadata["input_cols"],
        "normalize": metadata["normalize"],
        "params": metadata["params"],
        "history": metadata.get("history", {}),
    }
