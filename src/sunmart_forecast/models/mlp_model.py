"""Model B: Multi-Layer Perceptron (MLP) berbasis PyTorch untuk prediksi permintaan 7 hari.

Pola antarmuka dibuat sejajar dengan ``xgboost_model.py`` agar perbandingan adil:
- backtest : ``mlp(train, test, window, ...)`` -> satu angka per baris ``test``
- produksi : ``trained = train_mlp(train, ...)`` lalu ``predict_mlp(trained, rows)``
- aman     : ``predict_mlp_with_status(trained, rows)`` -> beri ``keterangan`` untuk riwayat singkat
- simpan   : ``save_mlp(trained, folder)`` dan ``load_mlp(folder)``
"""
from __future__ import annotations

import copy
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from sunmart_forecast.features.build import FEATURES, QTY_FEATURES
from sunmart_forecast.models.xgboost_model import sku_level

SUPPORTED_LOSSES = ("tweedie", "huber", "mae")


def set_seed(seed: int = 42) -> None:
    """Mengunci seed acak agar hasil training MLP dapat diulang."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class MLPNet(nn.Module):
    """Jaringan MLP sederhana untuk regresi permintaan non-negatif."""

    def __init__(
        self,
        in_features: int,
        hidden_dims: tuple[int, ...] = (64, 32),
        dropout: float = 0.1,
        init_output_mean: float = 1.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = in_features
        for dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = dim
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(prev_dim, 1)
        self.output_act = nn.Softplus()

        # Mulai bias output di sekitar rata-rata target latih agar epoch awal stabil
        target_mean = max(float(init_output_mean), 0.1)
        init_bias = target_mean if target_mean > 20.0 else math.log(math.expm1(target_mean))
        nn.init.constant_(self.head.bias, init_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.backbone(x)
        return self.output_act(self.head(hidden)).squeeze(-1)


def _prepare_feature_frame(rows: pd.DataFrame, features: list[str], normalize: bool) -> pd.DataFrame:
    """Menyiapkan tabel fitur sebelum scaling; mengikuti pola normalisasi Model A."""
    X = rows[list(features)].copy()
    if normalize:
        level = sku_level(rows)
        for col in QTY_FEATURES:
            if col in X.columns:
                X[col] = X[col] / level
        X["log_level"] = np.log1p(level)

    for col in X.columns:
        if col != "log_level":
            vals = np.nan_to_num(X[col].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            X[col] = np.log1p(np.clip(vals, 0.0, None))
        else:
            vals = np.nan_to_num(X[col].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            X[col] = vals
    return X


def _fit_scaler(X: np.ndarray) -> dict[str, list[float]]:
    """Menghitung rata-rata dan simpangan baku HANYA dari data latih."""
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    return {"mean": mean.astype(float).tolist(), "scale": scale.astype(float).tolist()}


def _apply_scaler(X: np.ndarray, scaler: dict[str, list[float]]) -> np.ndarray:
    """Menstandardisasi fitur memakai statistik scaler dari data latih."""
    mean = np.asarray(scaler["mean"], dtype=np.float32)
    scale = np.asarray(scaler["scale"], dtype=np.float32)
    scaled = (X.astype(np.float32) - mean) / scale
    return np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)


def _compute_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    loss_name: str,
    power: float,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Menghitung loss per sampel (tahan data banyak nol) lalu rata-rata berbobot."""
    if loss_name == "tweedie":
        if not (1.0 < power < 2.0):
            raise ValueError(f"power Tweedie harus di antara 1 dan 2, dapat {power}")
        mu = torch.clamp(pred, min=1e-6)
        losses = -(target * torch.pow(mu, 1.0 - power)) / (1.0 - power) + torch.pow(mu, 2.0 - power) / (2.0 - power)
    elif loss_name == "huber":
        losses = F.smooth_l1_loss(pred, target, reduction="none", beta=1.0)
    elif loss_name == "mae":
        losses = torch.abs(pred - target)
    else:
        raise ValueError(f"loss_name tidak dikenal: {loss_name}. Pilihan: {SUPPORTED_LOSSES}")

    if weight is not None:
        return (losses * weight).sum() / torch.clamp(weight.sum(), min=1e-8)
    return losses.mean()


def _split_internal_val(train: pd.DataFrame, val_frac: float = 0.15, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Memisahkan validasi internal dari ekor data latih agar early stopping tidak bocor."""
    n_rows = len(train)
    if n_rows < 20:
        return np.arange(n_rows), np.array([], dtype=int)

    if "forecast_date" in train.columns:
        unique_dates = np.sort(train["forecast_date"].unique())
        if len(unique_dates) >= 5:
            n_val_dates = max(1, int(round(len(unique_dates) * val_frac)))
            cutoff = unique_dates[-n_val_dates]
            val_mask = (train["forecast_date"] >= cutoff).to_numpy()
            tr_idx = np.flatnonzero(~val_mask)
            val_idx = np.flatnonzero(val_mask)
            if len(tr_idx) > 0 and len(val_idx) > 0:
                return tr_idx, val_idx

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_rows)
    n_val = max(1, int(round(n_rows * val_frac)))
    return perm[n_val:], perm[:n_val]


def _eval_loss(
    model: MLPNet,
    X_val: np.ndarray,
    y_val: np.ndarray,
    w_val: np.ndarray | None,
    loss_name: str,
    power: float,
) -> float:
    """Menghitung rata-rata loss validasi internal tanpa gradien."""
    model.eval()
    with torch.no_grad():
        xb = torch.from_numpy(X_val)
        yb = torch.from_numpy(y_val)
        wb = torch.from_numpy(w_val) if w_val is not None else None
        pred = model(xb)
        loss = _compute_loss(pred, yb, loss_name, power, wb)
    return float(loss.item())


def train_mlp(
    train: pd.DataFrame,
    features: list[str] = FEATURES,
    normalize: bool = False,
    loss_name: str = "tweedie",
    power: float = 1.2,
    hidden_dims: tuple[int, ...] = (64, 32),
    dropout: float = 0.1,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    epochs: int = 30,
    batch_size: int = 1024,
    patience: int = 5,
    seed: int = 42,
) -> dict:
    """Melatih model MLP dari tabel latih. Scaler hanya di-fit pada data latih."""
    if loss_name not in SUPPORTED_LOSSES:
        raise ValueError(f"loss_name harus salah satu dari {SUPPORTED_LOSSES}, dapat {loss_name}")

    set_seed(seed)
    feat_list = list(features)
    raw_df = _prepare_feature_frame(train, feat_list, normalize)
    input_cols = list(raw_df.columns)
    X_all = raw_df.to_numpy(dtype=np.float32)

    y_all = train["target"].to_numpy(dtype=np.float32)
    assert (y_all >= 0).all(), "Target permintaan tidak boleh negatif"

    w_all = None
    if normalize:
        level = sku_level(train).astype(np.float32)
        y_all = y_all / level
        w_all = level

    tr_idx, val_idx = _split_internal_val(train, val_frac=0.15, seed=seed)
    scaler = _fit_scaler(X_all[tr_idx])
    X_tr = _apply_scaler(X_all[tr_idx], scaler)
    y_tr = y_all[tr_idx]
    w_tr = w_all[tr_idx] if w_all is not None else None

    has_val = len(val_idx) > 0
    X_val = _apply_scaler(X_all[val_idx], scaler) if has_val else None
    y_val = y_all[val_idx] if has_val else None
    w_val = w_all[val_idx] if (has_val and w_all is not None) else None

    model = MLPNet(
        in_features=X_tr.shape[1],
        hidden_dims=tuple(hidden_dims),
        dropout=dropout,
        init_output_mean=float(y_tr.mean()),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    X_tr_t = torch.from_numpy(X_tr)
    y_tr_t = torch.from_numpy(y_tr)
    w_tr_t = torch.from_numpy(w_tr) if w_tr is not None else None
    n_tr = len(X_tr)
    step_size = min(batch_size, n_tr)
    generator = torch.Generator().manual_seed(seed)

    best_state = copy.deepcopy(model.state_dict())
    best_val_loss = float("inf")
    wait = 0
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, generator=generator)
        total_loss = 0.0
        for start in range(0, n_tr, step_size):
            idx = perm[start : start + step_size]
            xb = X_tr_t[idx]
            yb = y_tr_t[idx]
            wb = w_tr_t[idx] if w_tr_t is not None else None

            optimizer.zero_grad()
            pred = model(xb)
            loss = _compute_loss(pred, yb, loss_name, power, wb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += float(loss.item()) * len(idx)

        train_epoch_loss = total_loss / max(n_tr, 1)
        history["train_loss"].append(train_epoch_loss)

        if has_val:
            val_epoch_loss = _eval_loss(model, X_val, y_val, w_val, loss_name, power)
            history["val_loss"].append(val_epoch_loss)
            if val_epoch_loss < best_val_loss - 1e-6:
                best_val_loss = val_epoch_loss
                best_state = copy.deepcopy(model.state_dict())
                wait = 0
            else:
                wait += 1
                if epoch + 1 >= 5 and wait >= patience:
                    break
        else:
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    params = {
        "loss_name": loss_name,
        "power": power,
        "hidden_dims": list(hidden_dims),
        "dropout": dropout,
        "lr": lr,
        "weight_decay": weight_decay,
        "epochs": epochs,
        "batch_size": batch_size,
        "patience": patience,
        "seed": seed,
    }
    return {
        "model": model,
        "features": feat_list,
        "input_cols": input_cols,
        "normalize": normalize,
        "scaler": scaler,
        "params": params,
        "history": history,
    }


def predict_mlp(trained: dict, rows: pd.DataFrame) -> np.ndarray:
    """Meramal total penjualan 7 hari per baris ``rows``, non-negatif dalam satuan unit."""
    if len(rows) == 0:
        return np.array([], dtype=float)

    raw_df = _prepare_feature_frame(rows, trained["features"], trained["normalize"])
    X_scaled = _apply_scaler(raw_df[trained["input_cols"]].to_numpy(dtype=np.float32), trained["scaler"])

    model: MLPNet = trained["model"]
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(X_scaled)).cpu().numpy().astype(float)

    if trained["normalize"]:
        pred = pred * sku_level(rows)
    return np.clip(pred, 0.0, None)


def mlp(
    train: pd.DataFrame,
    test: pd.DataFrame,
    window: pd.DataFrame | None = None,
    features: list[str] = FEATURES,
    **kwargs,
) -> np.ndarray:
    """Latih lalu ramal dalam satu langkah (antarmuka seragam untuk backtest)."""
    trained = train_mlp(train, features=features, **kwargs)
    return predict_mlp(trained, test)


def predict_mlp_with_status(
    trained: dict,
    rows: pd.DataFrame,
    min_history_days: int = 56,
    min_sold_days: int = 4,
) -> pd.DataFrame:
    """Inferensi aman untuk produksi: produk berriwayat sangat singkat diberi keterangan, bukan error."""
    out = pd.DataFrame(index=rows.index)
    if "sku_id" in rows.columns:
        out["sku_id"] = rows["sku_id"].to_numpy()
    out["pred"] = 0.0
    out["keterangan"] = "ok"

    if len(rows) == 0:
        return out

    feat_cols = [col for col in trained["features"] if col in rows.columns]
    missing_cols = len(feat_cols) < len(trained["features"])
    if missing_cols:
        out["keterangan"] = "fitur_tidak_lengkap"
        return out

    feat_values = rows[trained["features"]].to_numpy(dtype=float)
    invalid_feat = ~np.isfinite(feat_values).all(axis=1)

    short_hist = np.zeros(len(rows), dtype=bool)
    if "history_days" in rows.columns:
        short_hist = rows["history_days"].fillna(0).to_numpy(dtype=float) < min_history_days

    tier_c = np.zeros(len(rows), dtype=bool)
    if "tier" in rows.columns:
        tier_c |= (rows["tier"].astype(str) == "C").to_numpy()
    if "sold_days_56" in rows.columns:
        tier_c |= (rows["sold_days_56"].fillna(0).to_numpy(dtype=float) < min_sold_days)
    if "demand_class" in rows.columns:
        tier_c |= (rows["demand_class"].astype(str) == "insufficient_data").to_numpy()

    valid_mask = ~(short_hist | invalid_feat | tier_c)
    if valid_mask.any():
        preds = predict_mlp(trained, rows.loc[valid_mask])
        out.loc[valid_mask, "pred"] = preds

    out.loc[tier_c & ~short_hist & ~invalid_feat, "keterangan"] = "riwayat_sangat_singkat_tier_c"
    out.loc[invalid_feat & ~short_hist, "keterangan"] = "fitur_tidak_lengkap"
    out.loc[short_hist, "keterangan"] = "riwayat_kurang_dari_56_hari"
    return out


def save_mlp(trained: dict, folder: str | Path, info: dict | None = None) -> None:
    """Menyimpan bobot model (model.pt) dan konfigurasi/scaler (metadata.json)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(trained["model"].state_dict(), folder / "model.pt")
    metadata = {
        "features": trained["features"],
        "input_cols": trained["input_cols"],
        "normalize": trained["normalize"],
        "scaler": trained["scaler"],
        "params": trained["params"],
        "history": trained["history"],
        "torch_version": torch.__version__,
        **(info or {}),
    }
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")


def load_mlp(folder: str | Path) -> dict:
    """Memuat kembali model MLP yang disimpan dengan ``save_mlp``."""
    folder = Path(folder)
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    params = metadata["params"]
    model = MLPNet(
        in_features=len(metadata["input_cols"]),
        hidden_dims=tuple(params["hidden_dims"]),
        dropout=params["dropout"],
    )
    state_dict = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return {
        "model": model,
        "features": metadata["features"],
        "input_cols": metadata["input_cols"],
        "normalize": metadata["normalize"],
        "scaler": metadata["scaler"],
        "params": params,
        "history": metadata.get("history", {}),
    }
