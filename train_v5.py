"""
RailForecast v5 — Backward-Compatible dengan app.py (Exact 71 Fitur)
===================================================================
Arsitektur Dual-Schema, Bebas Data Leakage:
  [A] Jalur Utama app.py (folder: models/, data/, assets/ — EXACT 71 FITUR):
      - Format meta.json, scaler.pkl (71 fitur), model_results.json,
        best_model_info.json, dan 12 model klasik tetap utuh 100% untuk app.py.
      - Bonus kompatibilitas app.py: kunci meta.json["calibration"] diisi
        otomatis dengan multiplier OOF Train per file model sehingga toggle
        kalibrasi Macro F1 di app.py langsung aktif.
      - Bugfix #1 (SMOTE): hanya menginterpolasi fitur kontinu; kolom one-hot
        stasiun/jalur & kalender diskrit disalin utuh dari baris anchor.
      - Bugfix #2 (HGB Early Stopping): pada SMOTE / SMOTE_Jitter, pencarian
        max_iter memakai internal validation slice BEBAS augmentasi (mencegah
        kebocoran pasangan asli <-> jitter-twin).
      - Bugfix #3 (Kalibrasi Anti-Overfit): multiplier Macro F1 di-fit dari
        prediksi Out-of-Fold (OOF) untuk model pohon dan internal holdout 20%
        Train-only untuk model Keras (bukan in-sample training fit).

  [B] Jalur Regresi & Klasifikasi Ordinal (71 Fitur — folder: models/v5/):
      - HGBR-Ordinal (log1p + squared_error) + K-Fold OOF cutoff (c1, c2)
      - HGBR-Ordinal (poisson pada raw pax) + K-Fold OOF cutoff (c1, c2)
      - FNN-Ordinal (cumulative BCE: P(y>=1), P(y>=2)) + cutoff (t1, t2)

  [C] Jalur Profil Dinamis v5 (71 + 14 = 85 Fitur — folder: models/v5/ & assets/v5/):
      Dipisahkan ke subfolder models/v5/ dan assets/v5/ agar discover_artifacts()
      di app.py tidak mencampur model 85 fitur / scaler_v5 / output 2-sigmoid
      ke dropdown 71 fitur app.py.
      - Kuantil & sparsity rute (5 fitur, train-only):
        Hist_Med_Pax, Hist_Q25_Pax, Hist_Q75_Pax, Hist_IQR_Pax, Hist_Pct_Zero
      - Profil dinamis Route x Time_Block (6 fitur, Empirical Bayes smoothing):
        Hist_RT_Avg_Pax, Hist_RT_Med_Pax, Hist_RT_Q25_Pax, Hist_RT_Q75_Pax,
        Hist_RT_Ratio, Hist_RT_Pct_Zero
      - Profil dinamis Route x Is_Weekend (3 fitur, Empirical Bayes smoothing):
        Hist_RW_Avg_Pax, Hist_RW_Med_Pax, Hist_RW_Ratio
      - Anti self-target-encoding: baris Train dihitung via Nested K-Fold OOF
        di dalam train_idx; Val/Test memakai tabel penuh train_idx.
      - Model v5: RF, HGB (unweighted), HGB (class_weight="balanced"),
        HGBR-Ordinal (log1p squared_error, poisson, log1p absolute_error),
        FNN-Ordinal (BCE), dan FNN-TL-Ordinal (Denoising AE + BCE).

Cara menjalankan:
    python train_v5.py --input Uts_Data.csv
    python train_v5.py --input Uts_Data.csv --target-mode per_line --granularity 6h
    python train_v5.py --input Uts_Data.csv --granularity day
    python train_v5.py --input Uts_Data.csv --skip-v5
    python train_v5.py --input Uts_Data.csv --oof-nn --smooth-m 25
    python train_v5.py --input Uts_Data.csv --fast  # debug cepat
"""

import argparse
import json
import math
import os
import time
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
warnings.filterwarnings("ignore")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import callbacks, layers, regularizers

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Palet ToQger (konsisten dengan app.py)
TOQ_RED = "#E60012"
TOQ_BLUE = "#0068B7"
TOQ_YELLOW = "#F5C518"
TOQ_GREEN = "#009E49"
TOQ_ORANGE = "#F37021"
TOQ_VIOLET = "#7B2CBF"
TOQ_DARK = "#121629"
TOQ_SLATE = "#64748B"
LINE_COLORS = {
    "Central": TOQ_RED,
    "Harbour": TOQ_BLUE,
    "Pune": TOQ_GREEN,
    "Western": TOQ_ORANGE,
}

GRANULARITY_HOURS = {
    "1h": 1,
    "4h": 4,
    "6h": 6,
    "day": 24,
}
PEAK_HOURS = {7, 8, 9, 10, 17, 18, 19, 20}

# EXACT 15 profile columns untuk skema 71 fitur app.py (JANGAN DIUBAH!)
PROFILE_COLS = [
    "Hist_Avg_Pax",
    "Hist_Std_Pax",
    "Hist_Avg_Bookings",
    "Hist_Avg_Revenue",
    "Hist_Avg_Fare_Per_Pax",
    "Hist_Avg_Group_Size",
    "Hist_Pct_Single",
    "Hist_Pct_Return",
    "Hist_Pct_Monthly",
    "Hist_Pct_Paperless",
    "Hist_Pct_UPI",
    "Hist_Pct_Cash",
    "Hist_Pct_Wallet",
    "Hist_Pct_Credit",
    "Hist_Pct_Debit",
]

# 14 fitur profil dinamis & kuantil baru untuk jalur v5 (71 + 14 = 85 fitur)
V5_ROUTE_QUANTILE_COLS = [
    "Hist_Med_Pax",
    "Hist_Q25_Pax",
    "Hist_Q75_Pax",
    "Hist_IQR_Pax",
    "Hist_Pct_Zero",
]
V5_RT_COLS = [
    "Hist_RT_Avg_Pax",
    "Hist_RT_Med_Pax",
    "Hist_RT_Q25_Pax",
    "Hist_RT_Q75_Pax",
    "Hist_RT_Ratio",
    "Hist_RT_Pct_Zero",
]
V5_RW_COLS = [
    "Hist_RW_Avg_Pax",
    "Hist_RW_Med_Pax",
    "Hist_RW_Ratio",
]
V5_DYNAMIC_COLS = V5_ROUTE_QUANTILE_COLS + V5_RT_COLS + V5_RW_COLS


def format_block_labels(block_hours: int) -> dict:
    if block_hours == 24:
        return {"0": "00:00–23:59 (Sehari Penuh)"}
    if block_hours == 6:
        names = {0: "Dini Hari", 1: "Pagi", 2: "Siang–Sore", 3: "Malam"}
        return {str(b): f"{b*6:02d}:00–{b*6+5:02d}:59 ({names[b]})" for b in range(4)}
    if block_hours == 4:
        return {str(b): f"{b*4:02d}:00–{b*4+3:02d}:59" for b in range(6)}
    return {str(h): f"{h:02d}:00–{h:02d}:59" for h in range(24)}


def block_is_peak(block_id: int, block_hours: int) -> int:
    if block_hours == 24:
        return 0
    hrs = set(range(block_id * block_hours, (block_id + 1) * block_hours))
    overlap = len(hrs & PEAK_HOURS)
    return int(overlap >= 1 if block_hours == 1 else overlap >= 2)


# ==============================================================================
# SMOTE (Bugfix: hanya interpolasi fitur kontinu; one-hot & diskrit tetap utuh)
# ==============================================================================
def smote_resample_numeric_only(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    cont_indices: list[int],
    k: int = 5,
    seed: int = SEED,
):
    counts = np.bincount(y_tr, minlength=3)
    pos_counts = counts[counts > 0]
    if len(pos_counts) == 0 or np.all(pos_counts == pos_counts.max()):
        return X_tr.astype(np.float32), y_tr.astype(np.int32)

    min_count = int(pos_counts.min())
    k_eff = max(1, min(k, min_count - 1))
    rng = np.random.default_rng(seed)
    classes, cls_counts = np.unique(y_tr, return_counts=True)
    max_c = int(cls_counts.max())
    cont_idx = np.array(cont_indices, dtype=np.int32)

    X_list, y_list = [X_tr.astype(np.float32)], [y_tr.astype(np.int32)]
    for cls, cnt in zip(classes, cls_counts):
        n_gen = max_c - int(cnt)
        if n_gen <= 0:
            continue
        X_cls = X_tr[y_tr == cls].astype(np.float32)
        X_cls_cont = X_cls[:, cont_idx]
        if len(X_cls) <= 1:
            chosen = np.zeros(n_gen, dtype=np.int32)
            synth = X_cls[chosen].copy()
        else:
            k_cls = max(1, min(k_eff, len(X_cls) - 1))
            nn = NearestNeighbors(n_neighbors=k_cls + 1, n_jobs=-1).fit(X_cls_cont)
            _, idx = nn.kneighbors(X_cls_cont)
            idx = idx[:, 1:]
            chosen = rng.integers(0, len(X_cls), size=n_gen)
            neigh = idx[chosen, rng.integers(0, k_cls, size=n_gen)]
            lam = rng.random((n_gen, 1), dtype=np.float32)
            synth = X_cls[chosen].copy()
            synth[:, cont_idx] = X_cls[chosen][:, cont_idx] + lam * (
                X_cls[neigh][:, cont_idx] - X_cls[chosen][:, cont_idx]
            )
        X_list.append(synth.astype(np.float32))
        y_list.append(np.full(n_gen, cls, dtype=np.int32))
    return np.vstack(X_list).astype(np.float32), np.concatenate(y_list).astype(np.int32)


def make_smote_jitter(
    X_tr_sc: np.ndarray,
    y_tr_raw: np.ndarray,
    cont_indices: list[int],
    k: int = 5,
    noise_std: float = 0.05,
    seed: int = SEED,
):
    X_sm, y_sm = smote_resample_numeric_only(X_tr_sc, y_tr_raw, cont_indices, k=k, seed=seed)
    rng = np.random.default_rng(seed)
    X_jit = X_sm.copy()
    X_jit[:, cont_indices] += rng.normal(
        0.0, noise_std, size=(len(X_jit), len(cont_indices))
    ).astype(np.float32)
    X_sj = np.vstack([X_sm, X_jit]).astype(np.float32)
    y_sj = np.concatenate([y_sm, y_sm]).astype(np.int32)
    return X_sm, y_sm, X_sj, y_sj


# ==============================================================================
# Arsitektur Keras: Multiclass, Denoising Autoencoder, & Ordinal (Cumulative BCE)
# ==============================================================================
def build_fnn_scratch(input_dim: int, num_classes: int = 3, lr: float = 1e-3, dropout_rate: float = 0.3, l2_val: float = 1e-3):
    inp = layers.Input(shape=(input_dim,), name="fnn_input")
    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(l2_val))(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(l2_val))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Dense(32, activation="relu")(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs=inp, outputs=out, name="FNN_Scratch")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_fnn_ordinal(input_dim: int, lr: float = 1e-3, dropout_rate: float = 0.3, l2_val: float = 1e-3):
    """Cumulative Ordinal Neural Net: output = [P(y>=1), P(y>=2)]."""
    inp = layers.Input(shape=(input_dim,), name="ord_input")
    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(l2_val))(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(l2_val))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Dense(32, activation="relu")(x)
    out = layers.Dense(2, activation="sigmoid", name="ord_out")(x)
    model = keras.Model(inputs=inp, outputs=out, name="FNN_Ordinal")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss="binary_crossentropy")
    return model


def build_denoising_autoencoder(input_dim: int, noise_std: float = 0.05, l2_val: float = 1e-4):
    enc_inp = layers.Input(shape=(input_dim,), name="enc_input")
    e = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(l2_val), name="enc_d1")(enc_inp)
    e = layers.BatchNormalization(name="enc_bn1")(e)
    e = layers.Dropout(0.20, name="enc_drop1")(e)
    e = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(l2_val), name="enc_d2")(e)
    e = layers.BatchNormalization(name="enc_bn2")(e)
    z = layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(l2_val), name="enc_z")(e)
    encoder = keras.Model(inputs=enc_inp, outputs=z, name="TabularEncoder")

    ae_inp = layers.Input(shape=(input_dim,), name="ae_input")
    noisy = layers.GaussianNoise(noise_std, name="ae_noise")(ae_inp)
    z_out = encoder(noisy)
    d = layers.Dense(64, activation="relu", name="dec_d1")(z_out)
    d = layers.BatchNormalization(name="dec_bn1")(d)
    d = layers.Dense(128, activation="relu", name="dec_d2")(d)
    recon = layers.Dense(input_dim, activation="linear", name="dec_out")(d)
    autoencoder = keras.Model(inputs=ae_inp, outputs=recon, name="DenoisingAutoencoder")
    autoencoder.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
    return encoder, autoencoder


def build_fnn_tl_from_encoder(encoder: keras.Model, input_dim: int, num_classes: int = 3):
    cls_inp = layers.Input(shape=(input_dim,), name="tl_input")
    z = encoder(cls_inp)
    h = layers.Dense(32, activation="relu", name="cls_h1")(z)
    h = layers.BatchNormalization(name="cls_bn1")(h)
    h = layers.Dropout(0.25, name="cls_drop1")(h)
    out = layers.Dense(num_classes, activation="softmax", name="cls_out")(h)
    return keras.Model(inputs=cls_inp, outputs=out, name="FNN_TL")


def build_fnn_tl_ordinal_from_encoder(encoder: keras.Model, input_dim: int):
    cls_inp = layers.Input(shape=(input_dim,), name="tl_ord_input")
    z = encoder(cls_inp)
    h = layers.Dense(32, activation="relu", name="tl_ord_h1")(z)
    h = layers.BatchNormalization(name="tl_ord_bn1")(h)
    h = layers.Dropout(0.25, name="tl_ord_drop1")(h)
    out = layers.Dense(2, activation="sigmoid", name="tl_ord_out")(h)
    return keras.Model(inputs=cls_inp, outputs=out, name="FNN_TL_Ordinal")


def encode_ordinal_targets(y: np.ndarray) -> np.ndarray:
    y_arr = y.astype(np.int32)
    return np.column_stack([(y_arr >= 1).astype(np.float32), (y_arr >= 2).astype(np.float32)])


def ordinal_outputs_to_probs_and_score(p_cum: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p1 = np.clip(p_cum[:, 0], 1e-6, 1.0 - 1e-6)
    p2 = np.clip(p_cum[:, 1], 1e-6, 1.0 - 1e-6)
    p2_mono = np.minimum(p1, p2)
    p_low = np.clip(1.0 - p1, 1e-6, 1.0)
    p_mid = np.clip(p1 - p2_mono, 1e-6, 1.0)
    p_high = np.clip(p2_mono, 1e-6, 1.0)
    probs = np.column_stack([p_low, p_mid, p_high]).astype(np.float32)
    probs /= probs.sum(axis=1, keepdims=True)
    score = (p1 + p2).astype(np.float32)
    return probs, score


# ==============================================================================
# Utilitas Metrik, Kalibrasi OOF Macro F1, & Cutoff Ordinal Monotonik
# ==============================================================================
def _fast_macro_f1_3c(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cm = np.bincount(y_true * 3 + y_pred, minlength=9).reshape(3, 3)
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(axis=1) + cm.sum(axis=0)
    f1s = np.where(denom > 0, (2.0 * tp) / denom, 0.0)
    return float(f1s.mean())


def _extreme_and_within1_from_cm(cm: np.ndarray) -> tuple[float, float]:
    total = float(cm.sum())
    if total <= 0:
        return 0.0, 0.0
    extreme_pct = ((cm[0, 2] + cm[2, 0]) / total) * 100.0
    return round(float(extreme_pct), 2), round(float(100.0 - extreme_pct), 2)


def tune_macro_f1_multipliers(probs_oof: np.ndarray, y_true: np.ndarray) -> tuple[list[float], float]:
    yt = y_true.astype(np.int32)
    p = probs_oof.astype(np.float32)
    best_f1, best_a = -1.0, (1.0, 1.0, 1.0)
    for a1 in np.linspace(0.75, 2.25, 16):
        for a2 in np.linspace(0.70, 1.60, 10):
            pred = np.argmax(p * np.array([1.0, a1, a2], dtype=np.float32), axis=1).astype(np.int32)
            f1 = _fast_macro_f1_3c(yt, pred)
            if f1 > best_f1:
                best_f1 = f1
                best_a = (1.0, float(a1), float(a2))
    for a1 in np.linspace(max(0.5, best_a[1] - 0.15), best_a[1] + 0.15, 13):
        for a2 in np.linspace(max(0.5, best_a[2] - 0.12), best_a[2] + 0.12, 13):
            pred = np.argmax(p * np.array([1.0, a1, a2], dtype=np.float32), axis=1).astype(np.int32)
            f1 = _fast_macro_f1_3c(yt, pred)
            if f1 > best_f1:
                best_f1 = f1
                best_a = (1.0, float(a1), float(a2))
    return [round(v, 4) for v in best_a], round(float(best_f1), 4)


def tune_ordinal_cutoffs(scores_oof: np.ndarray, y_true: np.ndarray) -> tuple[list[float], float]:
    yt = y_true.astype(np.int32)
    sc = scores_oof.astype(np.float32)
    qs = np.unique(np.quantile(sc, np.linspace(0.10, 0.90, 41)))
    if len(qs) < 3:
        c1, c2 = float(np.quantile(sc, 1 / 3)), float(np.quantile(sc, 2 / 3))
        if c2 <= c1:
            c2 = c1 + 1e-4
        pred = np.where(sc <= c1, 0, np.where(sc <= c2, 1, 2)).astype(np.int32)
        return [round(c1, 5), round(c2, 5)], round(_fast_macro_f1_3c(yt, pred), 4)

    best_f1, best_c = -1.0, (float(qs[0]), float(qs[-1]))
    for i in range(len(qs) - 2):
        c1 = qs[i]
        mask_low = sc <= c1
        for j in range(i + 1, len(qs)):
            c2 = qs[j]
            pred = np.where(mask_low, 0, np.where(sc <= c2, 1, 2)).astype(np.int32)
            f1 = _fast_macro_f1_3c(yt, pred)
            if f1 > best_f1:
                best_f1 = f1
                best_c = (float(c1), float(c2))

    iqr = float(np.quantile(sc, 0.75) - np.quantile(sc, 0.25))
    span = max(iqr * 0.12, float(qs[1] - qs[0]), 1e-4)
    c1_grid = np.linspace(best_c[0] - span, best_c[0] + span, 13)
    c2_grid = np.linspace(best_c[1] - span, best_c[1] + span, 13)
    for c1 in c1_grid:
        mask_low = sc <= c1
        for c2 in c2_grid:
            if c2 <= c1:
                continue
            pred = np.where(mask_low, 0, np.where(sc <= c2, 1, 2)).astype(np.int32)
            f1 = _fast_macro_f1_3c(yt, pred)
            if f1 > best_f1:
                best_f1 = f1
                best_c = (float(c1), float(c2))
    return [round(best_c[0], 5), round(best_c[1], 5)], round(float(best_f1), 4)


# ==============================================================================
# Early Stopping HGB Bersih (Bebas Kebocoran Jitter-Twin) & OOF Probabilities
# ==============================================================================
def find_best_hgb_iter(
    X_tr_raw_sc: np.ndarray,
    y_tr_raw: np.ndarray,
    aug_key: str,
    cont_indices: list[int],
    max_iter: int = 200,
    patience: int = 12,
    class_weight=None,
    seed: int = SEED,
) -> int:
    if len(y_tr_raw) < 50:
        return min(50, max_iter)
    X_sub, X_ival, y_sub, y_ival = train_test_split(
        X_tr_raw_sc, y_tr_raw, test_size=0.15, random_state=seed, stratify=y_tr_raw
    )
    if aug_key == "SMOTE":
        X_fit, y_fit = smote_resample_numeric_only(X_sub, y_sub, cont_indices, k=5, seed=seed)
    elif aug_key == "SMOTE_Jitter":
        _, _, X_fit, y_fit = make_smote_jitter(X_sub, y_sub, cont_indices, k=5, seed=seed)
    else:
        X_fit, y_fit = X_sub, y_sub

    probe = HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=0.05,
        max_depth=6,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=False,
        class_weight=class_weight,
        random_state=seed,
    )
    probe.fit(X_fit, y_fit)
    best_loss, best_it, no_imp = float("inf"), 15, 0
    for it_idx, p_ival in enumerate(probe.staged_predict_proba(X_ival), start=1):
        ll = log_loss(y_ival, p_ival, labels=[0, 1, 2])
        if ll < best_loss - 1e-5:
            best_loss = ll
            best_it = it_idx
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience and it_idx >= 15:
                break
    return int(max(15, best_it))


def get_oof_probs_tree(
    model_type: str,
    X_tr_raw_sc: np.ndarray,
    y_tr_raw: np.ndarray,
    aug_key: str,
    cont_indices: list[int],
    n_splits: int = 5,
    hgb_max_iter: int = 100,
    rf_n_estimators: int = 150,
    rf_max_depth: int = 10,
    rf_min_leaf: int = 25,
    class_weight=None,
    seed: int = SEED,
) -> np.ndarray:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros((len(y_tr_raw), 3), dtype=np.float32)
    for fold_i, (tr_i, oof_i) in enumerate(skf.split(X_tr_raw_sc, y_tr_raw)):
        X_f, y_f = X_tr_raw_sc[tr_i], y_tr_raw[tr_i]
        if aug_key == "SMOTE":
            X_f, y_f = smote_resample_numeric_only(X_f, y_f, cont_indices, k=5, seed=seed + fold_i)
        elif aug_key == "SMOTE_Jitter":
            _, _, X_f, y_f = make_smote_jitter(X_f, y_f, cont_indices, k=5, seed=seed + fold_i)

        if model_type == "rf":
            clf = RandomForestClassifier(
                n_estimators=rf_n_estimators,
                max_depth=rf_max_depth,
                min_samples_leaf=rf_min_leaf,
                class_weight=class_weight,
                random_state=seed + fold_i,
                n_jobs=-1,
            )
        else:
            clf = HistGradientBoostingClassifier(
                max_iter=hgb_max_iter,
                learning_rate=0.05,
                max_depth=6,
                min_samples_leaf=40,
                l2_regularization=1.0,
                early_stopping=False,
                class_weight=class_weight,
                random_state=seed + fold_i,
            )
        clf.fit(X_f, y_f)
        oof[oof_i] = clf.predict_proba(X_tr_raw_sc[oof_i]).astype(np.float32)
    return oof


# ==============================================================================
# Evaluasi Terstandarisasi
# ==============================================================================
def eval_probs(
    model_name, aug_key, aug_label, n_train, fit_sec,
    probs_tr_fit, y_tr_fit,
    probs_cal_src, y_cal_src,
    probs_va, y_va,
    probs_te, y_te,
    class_names,
    calibration_method: str = "OOF_Train_MacroF1",
):
    ptr_raw_arg = np.argmax(probs_tr_fit, axis=1)
    pva_raw = np.argmax(probs_va, axis=1)
    pte_raw = np.argmax(probs_te, axis=1)
    raw_val_f1 = float(f1_score(y_va, pva_raw, average="macro", zero_division=0))
    raw_te_f1 = float(f1_score(y_te, pte_raw, average="macro", zero_division=0))
    raw_val_acc = float(accuracy_score(y_va, pva_raw))
    raw_te_acc = float(accuracy_score(y_te, pte_raw))

    mult, tr_raw_cal_f1 = tune_macro_f1_multipliers(probs_cal_src, y_cal_src)
    m_arr = np.array(mult, dtype=np.float32)

    pcal_src = np.argmax(probs_cal_src * m_arr, axis=1)
    pva_cal = np.argmax(probs_va * m_arr, axis=1)
    pte_cal = np.argmax(probs_te * m_arr, axis=1)

    cal_val_f1 = float(f1_score(y_va, pva_cal, average="macro", zero_division=0))
    cal_te_f1 = float(f1_score(y_te, pte_cal, average="macro", zero_division=0))
    cal_val_acc = float(accuracy_score(y_va, pva_cal))
    cal_te_acc = float(accuracy_score(y_te, pte_cal))

    cm_cal = confusion_matrix(y_te, pte_cal, labels=[0, 1, 2])
    cm_raw = confusion_matrix(y_te, pte_raw, labels=[0, 1, 2])
    ext_pct, w1_pct = _extreme_and_within1_from_cm(cm_cal)

    return {
        "model": model_name,
        "aug_key": aug_key,
        "augmentation": aug_label,
        "n_train": int(n_train),
        "fit_sec": round(float(fit_sec), 2),
        "train_acc": round(float(accuracy_score(y_cal_src, pcal_src)), 4),
        "raw_train_acc_fit": round(float(accuracy_score(y_tr_fit, ptr_raw_arg)), 4),
        "val_acc": round(cal_val_acc, 4),
        "val_macro_f1": round(cal_val_f1, 4),
        "val_logloss": round(float(log_loss(y_va, probs_va, labels=[0, 1, 2])), 4),
        "test_acc": round(cal_te_acc, 4),
        "test_precision_macro": round(float(precision_score(y_te, pte_cal, average="macro", zero_division=0)), 4),
        "test_recall_macro": round(float(recall_score(y_te, pte_cal, average="macro", zero_division=0)), 4),
        "test_macro_f1": round(cal_te_f1, 4),
        "test_weighted_f1": round(float(f1_score(y_te, pte_cal, average="weighted", zero_division=0)), 4),
        "test_logloss": round(float(log_loss(y_te, probs_te, labels=[0, 1, 2])), 4),
        "raw_val_acc": round(raw_val_acc, 4),
        "raw_val_macro_f1": round(raw_val_f1, 4),
        "raw_test_acc": round(raw_te_acc, 4),
        "raw_test_macro_f1": round(raw_te_f1, 4),
        "macro_f1_multipliers": mult,
        "train_raw_cal_f1": tr_raw_cal_f1,
        "per_class_recall_test": {
            class_names[i]: round(float(recall_score(y_te == i, pte_cal == i, zero_division=0)), 4)
            for i in range(len(class_names))
        },
        "per_class_f1_test": {
            class_names[i]: round(float(f1_score(y_te == i, pte_cal == i, zero_division=0)), 4)
            for i in range(len(class_names))
        },
        "pred_dist_pct_test": {
            class_names[i]: round(float((pte_cal == i).mean() * 100), 2)
            for i in range(len(class_names))
        },
        "confusion_matrix_test": cm_cal.tolist(),
        "confusion_matrix_test_raw": cm_raw.tolist(),
        "per_class_precision_test": {
            class_names[i]: round(float(precision_score(y_te == i, pte_cal == i, zero_division=0)), 4)
            for i in range(len(class_names))
        },
        "extreme_error_pct_test": ext_pct,
        "within_1_class_pct_test": w1_pct,
        "calibration_method": calibration_method,
    }


def strip_for_app_json(res_list: list[dict]) -> list[dict]:
    allowed = {
        "model", "aug_key", "augmentation", "n_train", "fit_sec",
        "train_acc", "raw_train_acc_fit", "val_acc", "val_macro_f1", "val_logloss",
        "test_acc", "test_precision_macro", "test_recall_macro", "test_macro_f1",
        "test_weighted_f1", "test_logloss", "raw_val_acc", "raw_val_macro_f1",
        "raw_test_acc", "raw_test_macro_f1", "macro_f1_multipliers", "train_raw_cal_f1",
        "per_class_recall_test", "per_class_f1_test", "pred_dist_pct_test",
        "confusion_matrix_test", "confusion_matrix_test_raw",
        "n_iter_actual", "epochs_run", "ae_final_val_mse", "overfit_gap_pct",
    }
    cleaned = []
    for r in res_list:
        row = {k: v for k, v in r.items() if k in allowed}
        for opt in ("n_iter_actual", "epochs_run", "ae_final_val_mse"):
            row.setdefault(opt, None)
        cleaned.append(row)
    return cleaned


def eval_ordinal_scores(
    model_name: str,
    feature_set_tag: str,
    n_features: int,
    model_file: str,
    fit_sec: float,
    scores_cal_src: np.ndarray,
    y_cal_src: np.ndarray,
    scores_va: np.ndarray,
    y_va: np.ndarray,
    scores_te: np.ndarray,
    y_te: np.ndarray,
    raw_cutoffs: tuple[float, float],
    class_names: list[str],
    n_train: int,
    calibration_method: str,
    val_pax_true: np.ndarray | None = None,
    val_pax_pred: np.ndarray | None = None,
    test_pax_true: np.ndarray | None = None,
    test_pax_pred: np.ndarray | None = None,
    val_probs: np.ndarray | None = None,
    test_probs: np.ndarray | None = None,
    extra_fields: dict | None = None,
) -> dict:
    c1_r, c2_r = float(raw_cutoffs[0]), float(raw_cutoffs[1])
    pva_raw = np.where(scores_va <= c1_r, 0, np.where(scores_va <= c2_r, 1, 2)).astype(np.int32)
    pte_raw = np.where(scores_te <= c1_r, 0, np.where(scores_te <= c2_r, 1, 2)).astype(np.int32)

    cutoffs, tr_cal_f1 = tune_ordinal_cutoffs(scores_cal_src, y_cal_src)
    c1, c2 = cutoffs[0], cutoffs[1]
    pcal_src = np.where(scores_cal_src <= c1, 0, np.where(scores_cal_src <= c2, 1, 2)).astype(np.int32)
    pva_cal = np.where(scores_va <= c1, 0, np.where(scores_va <= c2, 1, 2)).astype(np.int32)
    pte_cal = np.where(scores_te <= c1, 0, np.where(scores_te <= c2, 1, 2)).astype(np.int32)

    cm_cal = confusion_matrix(y_te, pte_cal, labels=[0, 1, 2])
    cm_raw = confusion_matrix(y_te, pte_raw, labels=[0, 1, 2])
    ext_pct, w1_pct = _extreme_and_within1_from_cm(cm_cal)

    tr_acc = float(accuracy_score(y_cal_src, pcal_src))
    val_acc = float(accuracy_score(y_va, pva_cal))
    out = {
        "model": model_name,
        "feature_set": feature_set_tag,
        "n_features": int(n_features),
        "model_type": "ordinal",
        "model_file": model_file,
        "n_train": int(n_train),
        "fit_sec": round(float(fit_sec), 2),
        "train_acc": round(tr_acc, 4),
        "val_acc": round(val_acc, 4),
        "val_macro_f1": round(float(f1_score(y_va, pva_cal, average="macro", zero_division=0)), 4),
        "val_logloss": round(float(log_loss(y_va, val_probs, labels=[0, 1, 2])), 4) if val_probs is not None else None,
        "test_acc": round(float(accuracy_score(y_te, pte_cal)), 4),
        "test_precision_macro": round(float(precision_score(y_te, pte_cal, average="macro", zero_division=0)), 4),
        "test_recall_macro": round(float(recall_score(y_te, pte_cal, average="macro", zero_division=0)), 4),
        "test_macro_f1": round(float(f1_score(y_te, pte_cal, average="macro", zero_division=0)), 4),
        "test_weighted_f1": round(float(f1_score(y_te, pte_cal, average="weighted", zero_division=0)), 4),
        "test_logloss": round(float(log_loss(y_te, test_probs, labels=[0, 1, 2])), 4) if test_probs is not None else None,
        "raw_val_acc": round(float(accuracy_score(y_va, pva_raw)), 4),
        "raw_val_macro_f1": round(float(f1_score(y_va, pva_raw, average="macro", zero_division=0)), 4),
        "raw_test_acc": round(float(accuracy_score(y_te, pte_raw)), 4),
        "raw_test_macro_f1": round(float(f1_score(y_te, pte_raw, average="macro", zero_division=0)), 4),
        "ordinal_cutoffs": cutoffs,
        "raw_cutoffs": [round(c1_r, 5), round(c2_r, 5)],
        "train_raw_cal_f1": tr_cal_f1,
        "overfit_gap_pct": round((tr_acc - val_acc) * 100.0, 2),
        "per_class_precision_test": {
            class_names[i]: round(float(precision_score(y_te == i, pte_cal == i, zero_division=0)), 4)
            for i in range(len(class_names))
        },
        "per_class_recall_test": {
            class_names[i]: round(float(recall_score(y_te == i, pte_cal == i, zero_division=0)), 4)
            for i in range(len(class_names))
        },
        "per_class_f1_test": {
            class_names[i]: round(float(f1_score(y_te == i, pte_cal == i, zero_division=0)), 4)
            for i in range(len(class_names))
        },
        "pred_dist_pct_test": {
            class_names[i]: round(float((pte_cal == i).mean() * 100), 2)
            for i in range(len(class_names))
        },
        "extreme_error_pct_test": ext_pct,
        "within_1_class_pct_test": w1_pct,
        "val_mae_pax": round(float(mean_absolute_error(val_pax_true, val_pax_pred)), 3) if val_pax_true is not None else None,
        "test_mae_pax": round(float(mean_absolute_error(test_pax_true, test_pax_pred)), 3) if test_pax_true is not None else None,
        "val_rmse_pax": round(float(math.sqrt(mean_squared_error(val_pax_true, val_pax_pred))), 3) if val_pax_true is not None else None,
        "test_rmse_pax": round(float(math.sqrt(mean_squared_error(test_pax_true, test_pax_pred))), 3) if test_pax_true is not None else None,
        "confusion_matrix_test": cm_cal.tolist(),
        "confusion_matrix_test_raw": cm_raw.tolist(),
        "calibration_method": calibration_method,
    }
    if extra_fields:
        out.update(extra_fields)
    return out


# ==============================================================================
# Profil Historis 71 Fitur (EXACT app.py) & Profil Dinamis v5 (Train-Only + OOF)
# ==============================================================================
def compute_train_route_profiles(df_raw: pd.DataFrame, agg_df: pd.DataFrame, train_idx: np.ndarray):
    tr_agg = agg_df.loc[train_idx].copy()
    slot_keys = tr_agg[["Date_dt", "Time_Block", "Railway_Line", "From_Station", "To_Station"]].drop_duplicates()

    slot_stats = tr_agg.groupby(["Railway_Line", "From_Station", "To_Station"], as_index=False).agg(
        Hist_Avg_Pax=("Total_Passengers", "mean"),
        Hist_Std_Pax=("Total_Passengers", "std"),
        Hist_Avg_Bookings=("Total_Bookings", "mean"),
        Hist_Avg_Revenue=("Total_Revenue", "mean"),
    )
    slot_stats["Hist_Std_Pax"] = slot_stats["Hist_Std_Pax"].fillna(0.0)

    tr_tx = df_raw.merge(
        slot_keys, on=["Date_dt", "Time_Block", "Railway_Line", "From_Station", "To_Station"], how="inner"
    )
    tx_stats = tr_tx.groupby(["Railway_Line", "From_Station", "To_Station"], as_index=False).agg(
        Hist_Avg_Fare_Per_Pax=("Fare_Per_Pax", "mean"),
        Hist_Avg_Group_Size=("Passengers", "mean"),
        Hist_Pct_Single=("is_Single", "mean"),
        Hist_Pct_Return=("is_Return", "mean"),
        Hist_Pct_Monthly=("is_Monthly", "mean"),
        Hist_Pct_Paperless=("is_Paperless", "mean"),
        Hist_Pct_UPI=("is_UPI", "mean"),
        Hist_Pct_Cash=("is_Cash", "mean"),
        Hist_Pct_Wallet=("is_Wallet", "mean"),
        Hist_Pct_Credit=("is_Credit", "mean"),
        Hist_Pct_Debit=("is_Debit", "mean"),
    )

    prof_df = slot_stats.merge(tx_stats, on=["Railway_Line", "From_Station", "To_Station"], how="left")
    global_fallback = {
        "Hist_Avg_Pax": float(tr_agg["Total_Passengers"].mean()),
        "Hist_Std_Pax": float(tr_agg["Total_Passengers"].std()) if len(tr_agg) > 1 else 0.0,
        "Hist_Avg_Bookings": float(tr_agg["Total_Bookings"].mean()),
        "Hist_Avg_Revenue": float(tr_agg["Total_Revenue"].mean()),
        "Hist_Avg_Fare_Per_Pax": float(tr_tx["Fare_Per_Pax"].mean()) if len(tr_tx) else 0.0,
        "Hist_Avg_Group_Size": float(tr_tx["Passengers"].mean()) if len(tr_tx) else 1.0,
        "Hist_Pct_Single": float(tr_tx["is_Single"].mean()) if len(tr_tx) else 0.0,
        "Hist_Pct_Return": float(tr_tx["is_Return"].mean()) if len(tr_tx) else 0.0,
        "Hist_Pct_Monthly": float(tr_tx["is_Monthly"].mean()) if len(tr_tx) else 0.0,
        "Hist_Pct_Paperless": float(tr_tx["is_Paperless"].mean()) if len(tr_tx) else 0.0,
        "Hist_Pct_UPI": float(tr_tx["is_UPI"].mean()) if len(tr_tx) else 0.0,
        "Hist_Pct_Cash": float(tr_tx["is_Cash"].mean()) if len(tr_tx) else 0.0,
        "Hist_Pct_Wallet": float(tr_tx["is_Wallet"].mean()) if len(tr_tx) else 0.0,
        "Hist_Pct_Credit": float(tr_tx["is_Credit"].mean()) if len(tr_tx) else 0.0,
        "Hist_Pct_Debit": float(tr_tx["is_Debit"].mean()) if len(tr_tx) else 0.0,
    }
    for c in PROFILE_COLS:
        if math.isnan(global_fallback[c]):
            global_fallback[c] = 0.0
        prof_df[c] = prof_df[c].fillna(global_fallback[c]).astype(np.float32)

    # Catatan: menjaga key "Line||From||To" persis seperti train.py v4 & check_artifacts.py
    route_profiles = {}
    for _, row in prof_df.iterrows():
        key = f"{row['Railway_Line']}||{row['From_Station']}||{row['To_Station']}"
        route_profiles[key] = {c: round(float(row[c]), 6) for c in PROFILE_COLS}

    global_fallback_rounded = {c: round(float(v), 6) for c, v in global_fallback.items()}
    return prof_df, route_profiles, global_fallback_rounded


def _fit_dynamic_profile_tables(tr_df: pd.DataFrame, smooth_m: float = 20.0) -> dict:
    tr = tr_df.copy()
    tr["Is_Weekend"] = tr["DayOfWeek"].isin([5, 6]).astype(np.int32)
    tr["_is_zero"] = (tr["Total_Bookings"] == 0).astype(np.float32)

    g_avg = float(tr["Total_Passengers"].mean())
    g_med = float(tr["Total_Passengers"].median())
    g_q25 = float(tr["Total_Passengers"].quantile(0.25))
    g_q75 = float(tr["Total_Passengers"].quantile(0.75))
    g_iqr = float(g_q75 - g_q25)
    g_zero = float(tr["_is_zero"].mean())

    r_cols = ["Railway_Line", "From_Station", "To_Station"]
    route_q = tr.groupby(r_cols)["Total_Passengers"].agg(
        _r_avg="mean",
        Hist_Med_Pax="median",
        Hist_Q25_Pax=lambda s: float(np.quantile(s, 0.25)),
        Hist_Q75_Pax=lambda s: float(np.quantile(s, 0.75)),
    ).reset_index()
    r_zero = tr.groupby(r_cols, as_index=False)["_is_zero"].mean().rename(columns={"_is_zero": "Hist_Pct_Zero"})
    route_q = route_q.merge(r_zero, on=r_cols, how="left")
    route_q["Hist_IQR_Pax"] = route_q["Hist_Q75_Pax"] - route_q["Hist_Q25_Pax"]

    rt_cols = r_cols + ["Time_Block"]
    rt_agg = tr.groupby(rt_cols)["Total_Passengers"].agg(
        rt_sum="sum",
        rt_cnt="count",
        Hist_RT_Med_Pax="median",
        Hist_RT_Q25_Pax=lambda s: float(np.quantile(s, 0.25)),
        Hist_RT_Q75_Pax=lambda s: float(np.quantile(s, 0.75)),
    ).reset_index()
    rt_z = tr.groupby(rt_cols, as_index=False)["_is_zero"].agg(rt_zsum="sum")
    rt_agg = rt_agg.merge(rt_z, on=rt_cols, how="left")
    rt_agg = rt_agg.merge(route_q[r_cols + ["_r_avg", "Hist_Pct_Zero"]], on=r_cols, how="left")
    rt_agg["Hist_RT_Avg_Pax"] = (rt_agg["rt_sum"] + smooth_m * rt_agg["_r_avg"]) / (rt_agg["rt_cnt"] + smooth_m)
    rt_agg["Hist_RT_Ratio"] = rt_agg["Hist_RT_Avg_Pax"] / (rt_agg["_r_avg"] + 1e-3)
    rt_agg["Hist_RT_Pct_Zero"] = (rt_agg["rt_zsum"] + smooth_m * rt_agg["Hist_Pct_Zero"]) / (rt_agg["rt_cnt"] + smooth_m)
    rt_tbl = rt_agg[rt_cols + V5_RT_COLS].copy()

    rw_cols = r_cols + ["Is_Weekend"]
    rw_agg = tr.groupby(rw_cols, as_index=False).agg(
        rw_sum=("Total_Passengers", "sum"),
        rw_cnt=("Total_Passengers", "count"),
        Hist_RW_Med_Pax=("Total_Passengers", "median"),
    ).merge(route_q[r_cols + ["_r_avg"]], on=r_cols, how="left")
    rw_agg["Hist_RW_Avg_Pax"] = (rw_agg["rw_sum"] + smooth_m * rw_agg["_r_avg"]) / (rw_agg["rw_cnt"] + smooth_m)
    rw_agg["Hist_RW_Ratio"] = rw_agg["Hist_RW_Avg_Pax"] / (rw_agg["_r_avg"] + 1e-3)
    rw_tbl = rw_agg[rw_cols + V5_RW_COLS].copy()

    route_tbl = route_q[r_cols + ["_r_avg"] + V5_ROUTE_QUANTILE_COLS].copy()
    fb = {
        "_r_avg": g_avg,
        "Hist_Med_Pax": g_med,
        "Hist_Q25_Pax": g_q25,
        "Hist_Q75_Pax": g_q75,
        "Hist_IQR_Pax": g_iqr,
        "Hist_Pct_Zero": g_zero,
        "Hist_RT_Avg_Pax": g_avg,
        "Hist_RT_Med_Pax": g_med,
        "Hist_RT_Q25_Pax": g_q25,
        "Hist_RT_Q75_Pax": g_q75,
        "Hist_RT_Ratio": 1.0,
        "Hist_RT_Pct_Zero": g_zero,
        "Hist_RW_Avg_Pax": g_avg,
        "Hist_RW_Med_Pax": g_med,
        "Hist_RW_Ratio": 1.0,
    }
    return {"route_tbl": route_tbl, "rt_tbl": rt_tbl, "rw_tbl": rw_tbl, "fallback": fb}


def _apply_dynamic_profile_tables(df_like: pd.DataFrame, tables: dict) -> pd.DataFrame:
    base = df_like[["Railway_Line", "From_Station", "To_Station", "Time_Block"]].copy()
    base["Is_Weekend"] = df_like["DayOfWeek"].isin([5, 6]).astype(np.int32).values
    fb = tables["fallback"]

    m = base.merge(tables["route_tbl"], on=["Railway_Line", "From_Station", "To_Station"], how="left")
    m = m.merge(tables["rt_tbl"], on=["Railway_Line", "From_Station", "To_Station", "Time_Block"], how="left")
    m = m.merge(tables["rw_tbl"], on=["Railway_Line", "From_Station", "To_Station", "Is_Weekend"], how="left")

    r_avg = m["_r_avg"].fillna(fb["_r_avg"])
    r_med = m["Hist_Med_Pax"].fillna(fb["Hist_Med_Pax"])
    r_q25 = m["Hist_Q25_Pax"].fillna(fb["Hist_Q25_Pax"])
    r_q75 = m["Hist_Q75_Pax"].fillna(fb["Hist_Q75_Pax"])
    r_zero = m["Hist_Pct_Zero"].fillna(fb["Hist_Pct_Zero"])

    out = pd.DataFrame(index=m.index)
    out["Hist_Med_Pax"] = r_med
    out["Hist_Q25_Pax"] = r_q25
    out["Hist_Q75_Pax"] = r_q75
    out["Hist_IQR_Pax"] = m["Hist_IQR_Pax"].fillna(r_q75 - r_q25)
    out["Hist_Pct_Zero"] = r_zero
    out["Hist_RT_Avg_Pax"] = m["Hist_RT_Avg_Pax"].fillna(r_avg)
    out["Hist_RT_Med_Pax"] = m["Hist_RT_Med_Pax"].fillna(r_med)
    out["Hist_RT_Q25_Pax"] = m["Hist_RT_Q25_Pax"].fillna(r_q25)
    out["Hist_RT_Q75_Pax"] = m["Hist_RT_Q75_Pax"].fillna(r_q75)
    out["Hist_RT_Ratio"] = m["Hist_RT_Ratio"].fillna(1.0)
    out["Hist_RT_Pct_Zero"] = m["Hist_RT_Pct_Zero"].fillna(r_zero)
    out["Hist_RW_Avg_Pax"] = m["Hist_RW_Avg_Pax"].fillna(r_avg)
    out["Hist_RW_Med_Pax"] = m["Hist_RW_Med_Pax"].fillna(r_med)
    out["Hist_RW_Ratio"] = m["Hist_RW_Ratio"].fillna(1.0)
    return out[V5_DYNAMIC_COLS].astype(np.float32)


def build_dynamic_features_oof_and_eval(
    agg_df: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    n_splits: int = 5,
    smooth_m: float = 20.0,
    seed: int = SEED,
):
    tr_full = agg_df.loc[train_idx].reset_index(drop=True)
    y_tr_strat = tr_full["Demand_Class"].values
    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr_dyn = np.zeros((len(tr_full), len(V5_DYNAMIC_COLS)), dtype=np.float32)
    for in_i, out_i in kf.split(tr_full, y_tr_strat):
        tbl_f = _fit_dynamic_profile_tables(tr_full.iloc[in_i], smooth_m=smooth_m)
        tr_dyn[out_i] = _apply_dynamic_profile_tables(tr_full.iloc[out_i], tbl_f).values

    tbl_full = _fit_dynamic_profile_tables(tr_full, smooth_m=smooth_m)
    va_dyn = _apply_dynamic_profile_tables(agg_df.loc[val_idx].reset_index(drop=True), tbl_full).values
    te_dyn = _apply_dynamic_profile_tables(agg_df.loc[test_idx].reset_index(drop=True), tbl_full).values

    route_q_dict = {
        f"{row['Railway_Line']}||{row['From_Station']}||{row['To_Station']}": {
            c: round(float(row[c]), 6) for c in V5_ROUTE_QUANTILE_COLS
        }
        for _, row in tbl_full["route_tbl"].iterrows()
    }
    rt_dict = {
        f"{row['Railway_Line']}||{row['From_Station']}||{row['To_Station']}||{int(row['Time_Block'])}": {
            c: round(float(row[c]), 6) for c in V5_RT_COLS
        }
        for _, row in tbl_full["rt_tbl"].iterrows()
    }
    rw_dict = {
        f"{row['Railway_Line']}||{row['From_Station']}||{row['To_Station']}||{int(row['Is_Weekend'])}": {
            c: round(float(row[c]), 6) for c in V5_RW_COLS
        }
        for _, row in tbl_full["rw_tbl"].iterrows()
    }
    fb_rounded = {c: round(float(tbl_full["fallback"][c]), 6) for c in V5_DYNAMIC_COLS}
    return tr_dyn, va_dyn, te_dyn, {
        "route_quantiles": route_q_dict,
        "rt_profiles": rt_dict,
        "rw_profiles": rw_dict,
        "global_fallback": fb_rounded,
    }


def build_feature_matrix(
    df_like: pd.DataFrame,
    prof_df: pd.DataFrame,
    global_fallback: dict,
    all_lines: list[str],
    all_from_stations: list[str],
    all_to_stations: list[str],
    n_blocks: int,
    block_hours: int,
) -> tuple[np.ndarray, list[str], list[int]]:
    """EXACT 71 fitur identik dengan skema train.py v4 & app.py."""
    month_num = df_like["MonthNum"].values.astype(np.float32)
    day_of_month = df_like["DayOfMonth"].values.astype(np.float32)
    day_of_week = df_like["DayOfWeek"].values.astype(np.float32)
    day_of_year = df_like["DayOfYear"].values.astype(np.float32)
    week = df_like["Week"].values.astype(np.float32)
    time_block = df_like["Time_Block"].values.astype(np.int32)
    block_start_hour = (time_block * block_hours).astype(np.float32)
    is_weekend = df_like["DayOfWeek"].isin([5, 6]).astype(np.float32).values
    is_peak = np.array([block_is_peak(int(b), block_hours) for b in time_block], dtype=np.float32)

    cols = {
        "MonthNum": month_num,
        "DayOfMonth": day_of_month,
        "DayOfWeek": day_of_week,
        "DayOfYear": day_of_year,
        "Week": week,
        "Time_Block": time_block.astype(np.float32),
        "Block_Start_Hour": block_start_hour,
        "Is_Weekend": is_weekend,
        "Is_Peak_Block": is_peak,
        "Block_Sin": np.sin(2 * np.pi * time_block / max(1, n_blocks)).astype(np.float32),
        "Block_Cos": np.cos(2 * np.pi * time_block / max(1, n_blocks)).astype(np.float32),
        "Month_Sin": np.sin(2 * np.pi * month_num / 12.0).astype(np.float32),
        "Month_Cos": np.cos(2 * np.pi * month_num / 12.0).astype(np.float32),
        "Dow_Sin": np.sin(2 * np.pi * day_of_week / 7.0).astype(np.float32),
        "Dow_Cos": np.cos(2 * np.pi * day_of_week / 7.0).astype(np.float32),
        "City_Mumbai": (df_like["City"].astype(str).values == "Mumbai").astype(np.float32),
    }

    line_arr = df_like["Railway_Line"].astype(str).values
    for ln in all_lines:
        cols[f"Line_{ln}"] = (line_arr == ln).astype(np.float32)

    from_arr = df_like["From_Station"].astype(str).values
    for st in all_from_stations:
        cols[f"From_{st}"] = (from_arr == st).astype(np.float32)

    to_arr = df_like["To_Station"].astype(str).values
    for st in all_to_stations:
        cols[f"To_{st}"] = (to_arr == st).astype(np.float32)

    merged_prof = df_like[["Railway_Line", "From_Station", "To_Station"]].merge(
        prof_df, on=["Railway_Line", "From_Station", "To_Station"], how="left"
    )
    for c in PROFILE_COLS:
        cols[c] = merged_prof[c].fillna(global_fallback[c]).values.astype(np.float32)

    feat_df = pd.DataFrame(cols)
    feature_cols = list(feat_df.columns)
    cont_cols = ["Block_Sin", "Block_Cos", "Month_Sin", "Month_Cos", "Dow_Sin", "Dow_Cos"] + PROFILE_COLS
    cont_indices = [feature_cols.index(c) for c in cont_cols]
    return feat_df.values.astype(np.float32), feature_cols, cont_indices


# ==============================================================================
# Helper Training HGBR Ordinal & Keras Kalibrasi / Ordinal
# ==============================================================================
def train_eval_hgbr_ordinal(
    model_name: str,
    feature_set_tag: str,
    model_file: str,
    X_tr: np.ndarray,
    y_tr_pax: np.ndarray,
    y_tr_cls: np.ndarray,
    X_va: np.ndarray,
    y_va_pax: np.ndarray,
    y_va_cls: np.ndarray,
    X_te: np.ndarray,
    y_te_pax: np.ndarray,
    y_te_cls: np.ndarray,
    tertile_raw: tuple[float, float],
    class_names: list[str],
    loss: str = "squared_error",
    use_log1p: bool = True,
    n_splits: int = 5,
    max_iter: int = 300,
    seed: int = SEED,
):
    ts = time.time()
    y_target = np.log1p(y_tr_pax.astype(np.float32)) if use_log1p else y_tr_pax.astype(np.float32)
    raw_cut = (
        (float(np.log1p(tertile_raw[0])), float(np.log1p(tertile_raw[1])))
        if use_log1p
        else (float(tertile_raw[0]), float(tertile_raw[1]))
    )

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_pred = np.zeros(len(y_target), dtype=np.float32)
    for fi, (tr_i, oof_i) in enumerate(kf.split(X_tr)):
        m = HistGradientBoostingRegressor(
            loss=loss,
            max_iter=max_iter,
            learning_rate=0.05,
            max_depth=6,
            min_samples_leaf=40,
            l2_regularization=2.0,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=15,
            random_state=seed + fi,
        )
        m.fit(X_tr[tr_i], y_target[tr_i])
        oof_pred[oof_i] = m.predict(X_tr[oof_i]).astype(np.float32)
    if not use_log1p:
        oof_pred = np.clip(oof_pred, 0.0, None)

    reg = HistGradientBoostingRegressor(
        loss=loss,
        max_iter=max_iter,
        learning_rate=0.05,
        max_depth=6,
        min_samples_leaf=40,
        l2_regularization=2.0,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=15,
        random_state=seed,
    )
    reg.fit(X_tr, y_target)
    fit_sec = time.time() - ts
    joblib.dump(reg, model_file)

    pred_va = reg.predict(X_va).astype(np.float32)
    pred_te = reg.predict(X_te).astype(np.float32)
    if use_log1p:
        va_pax_p = np.expm1(np.clip(pred_va, 0.0, 20.0))
        te_pax_p = np.expm1(np.clip(pred_te, 0.0, 20.0))
    else:
        pred_va = np.clip(pred_va, 0.0, None)
        pred_te = np.clip(pred_te, 0.0, None)
        va_pax_p = pred_va
        te_pax_p = pred_te

    res = eval_ordinal_scores(
        model_name=model_name,
        feature_set_tag=feature_set_tag,
        n_features=X_tr.shape[1],
        model_file=model_file,
        fit_sec=fit_sec,
        scores_cal_src=oof_pred,
        y_cal_src=y_tr_cls,
        scores_va=pred_va,
        y_va=y_va_cls,
        scores_te=pred_te,
        y_te=y_te_cls,
        raw_cutoffs=raw_cut,
        class_names=class_names,
        n_train=len(y_tr_cls),
        calibration_method=f"{n_splits}Fold_OOF_Train_OrdinalCutoff",
        val_pax_true=y_va_pax,
        val_pax_pred=va_pax_p,
        test_pax_true=y_te_pax,
        test_pax_pred=te_pax_p,
        extra_fields={
            "loss": loss,
            "target_transform": "log1p" if use_log1p else "raw_count",
            "n_iter_actual": int(reg.n_iter_),
        },
    )
    return res, reg


def get_cal_probs_fnn(
    X_tr_sc: np.ndarray,
    y_tr_raw: np.ndarray,
    aug_key: str,
    cont_indices: list[int],
    epochs: int,
    batch_size: int,
    oof_nn: bool = False,
    n_splits: int = 3,
    seed: int = SEED,
):
    if oof_nn:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        oof = np.zeros((len(y_tr_raw), 3), dtype=np.float32)
        for fi, (tr_i, cal_i) in enumerate(skf.split(X_tr_sc, y_tr_raw)):
            X_f, y_f = X_tr_sc[tr_i], y_tr_raw[tr_i]
            if aug_key == "SMOTE":
                X_f, y_f = smote_resample_numeric_only(X_f, y_f, cont_indices, k=5, seed=seed + fi)
            elif aug_key == "SMOTE_Jitter":
                _, _, X_f, y_f = make_smote_jitter(X_f, y_f, cont_indices, k=5, seed=seed + fi)
            tf.keras.utils.set_random_seed(seed + fi)
            m = build_fnn_scratch(X_f.shape[1], num_classes=3, lr=1e-3, dropout_rate=0.3, l2_val=1e-3)
            m.fit(
                X_f, y_f, validation_data=(X_tr_sc[cal_i], y_tr_raw[cal_i]),
                epochs=epochs, batch_size=batch_size,
                callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)],
                verbose=0,
            )
            oof[cal_i] = m.predict(X_tr_sc[cal_i], batch_size=2048, verbose=0).astype(np.float32)
        return oof, y_tr_raw, f"{n_splits}Fold_OOF_Train_MacroF1"

    X_sub, X_cal, y_sub, y_cal = train_test_split(
        X_tr_sc, y_tr_raw, test_size=0.20, random_state=seed, stratify=y_tr_raw
    )
    if aug_key == "SMOTE":
        X_fit, y_fit = smote_resample_numeric_only(X_sub, y_sub, cont_indices, k=5, seed=seed)
    elif aug_key == "SMOTE_Jitter":
        _, _, X_fit, y_fit = make_smote_jitter(X_sub, y_sub, cont_indices, k=5, seed=seed)
    else:
        X_fit, y_fit = X_sub, y_sub
    tf.keras.utils.set_random_seed(seed + 7)
    m = build_fnn_scratch(X_fit.shape[1], num_classes=3, lr=1e-3, dropout_rate=0.3, l2_val=1e-3)
    m.fit(
        X_fit, y_fit, validation_data=(X_cal, y_cal),
        epochs=epochs, batch_size=batch_size,
        callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)],
        verbose=0,
    )
    p_cal = m.predict(X_cal, batch_size=2048, verbose=0).astype(np.float32)
    return p_cal, y_cal, "Internal_Holdout20_Train_MacroF1"


def get_cal_probs_fnn_tl(
    X_tr_sc: np.ndarray,
    y_tr_raw: np.ndarray,
    aug_key: str,
    cont_indices: list[int],
    ae_epochs: int,
    warmup_epochs: int,
    epochs: int,
    batch_size: int,
    seed: int = SEED,
):
    X_sub, X_cal, y_sub, y_cal = train_test_split(
        X_tr_sc, y_tr_raw, test_size=0.20, random_state=seed, stratify=y_tr_raw
    )
    if aug_key == "SMOTE":
        X_fit, y_fit = smote_resample_numeric_only(X_sub, y_sub, cont_indices, k=5, seed=seed)
    elif aug_key == "SMOTE_Jitter":
        _, _, X_fit, y_fit = make_smote_jitter(X_sub, y_sub, cont_indices, k=5, seed=seed)
    else:
        X_fit, y_fit = X_sub, y_sub
    tf.keras.utils.set_random_seed(seed + 107)
    enc, ae = build_denoising_autoencoder(X_fit.shape[1], noise_std=0.05, l2_val=1e-4)
    ae.fit(
        X_fit, X_fit, validation_data=(X_cal, X_cal),
        epochs=ae_epochs, batch_size=batch_size,
        callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)],
        verbose=0,
    )
    tl = build_fnn_tl_from_encoder(enc, X_fit.shape[1], num_classes=3)
    enc.trainable = False
    tl.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    tl.fit(
        X_fit, y_fit, validation_data=(X_cal, y_cal),
        epochs=warmup_epochs, batch_size=batch_size,
        callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)],
        verbose=0,
    )
    enc.trainable = True
    tl.compile(optimizer=keras.optimizers.Adam(2e-4), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    tl.fit(
        X_fit, y_fit, validation_data=(X_cal, y_cal),
        epochs=epochs, batch_size=batch_size,
        callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)],
        verbose=0,
    )
    p_cal = tl.predict(X_cal, batch_size=2048, verbose=0).astype(np.float32)
    return p_cal, y_cal, "Internal_Holdout20_Train_MacroF1"


def train_eval_fnn_ordinal(
    model_name: str,
    feature_set_tag: str,
    model_file: str,
    X_tr_sc: np.ndarray,
    y_tr_cls: np.ndarray,
    X_va_sc: np.ndarray,
    y_va_cls: np.ndarray,
    X_te_sc: np.ndarray,
    y_te_cls: np.ndarray,
    class_names: list[str],
    epochs: int,
    batch_size: int,
    use_tl: bool = False,
    ae_epochs: int = 8,
    warmup_epochs: int = 5,
    encoder_file: str | None = None,
    seed: int = SEED,
) -> dict:
    ts = time.time()
    y_tr_ord = encode_ordinal_targets(y_tr_cls)
    y_va_ord = encode_ordinal_targets(y_va_cls)

    X_sub, X_cal, y_sub, y_cal = train_test_split(
        X_tr_sc, y_tr_cls, test_size=0.20, random_state=seed, stratify=y_tr_cls
    )
    y_sub_ord, y_cal_ord = encode_ordinal_targets(y_sub), encode_ordinal_targets(y_cal)
    tf.keras.utils.set_random_seed(seed + 200)
    if use_tl:
        enc_c, ae_c = build_denoising_autoencoder(X_sub.shape[1], noise_std=0.05, l2_val=1e-4)
        ae_c.fit(X_sub, X_sub, validation_data=(X_cal, X_cal), epochs=ae_epochs, batch_size=batch_size,
                 callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)], verbose=0)
        mc = build_fnn_tl_ordinal_from_encoder(enc_c, X_sub.shape[1])
        enc_c.trainable = False
        mc.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
        mc.fit(X_sub, y_sub_ord, validation_data=(X_cal, y_cal_ord), epochs=warmup_epochs, batch_size=batch_size,
               callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)], verbose=0)
        enc_c.trainable = True
        mc.compile(optimizer=keras.optimizers.Adam(2e-4), loss="binary_crossentropy")
        mc.fit(X_sub, y_sub_ord, validation_data=(X_cal, y_cal_ord), epochs=epochs, batch_size=batch_size,
               callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)], verbose=0)
    else:
        mc = build_fnn_ordinal(X_sub.shape[1], lr=1e-3, dropout_rate=0.3, l2_val=1e-3)
        mc.fit(X_sub, y_sub_ord, validation_data=(X_cal, y_cal_ord), epochs=epochs, batch_size=batch_size,
               callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)], verbose=0)
    _, score_cal = ordinal_outputs_to_probs_and_score(mc.predict(X_cal, batch_size=2048, verbose=0))

    tf.keras.utils.set_random_seed(seed + 300)
    ae_final_mse = None
    if use_tl:
        enc, ae = build_denoising_autoencoder(X_tr_sc.shape[1], noise_std=0.05, l2_val=1e-4)
        ae_h = ae.fit(
            X_tr_sc, X_tr_sc, validation_data=(X_va_sc, X_va_sc),
            epochs=ae_epochs, batch_size=batch_size,
            callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)],
            verbose=0,
        )
        ae_final_mse = round(float(min(ae_h.history["val_loss"])), 5)
        if encoder_file:
            enc.save(encoder_file)
        model = build_fnn_tl_ordinal_from_encoder(enc, X_tr_sc.shape[1])
        enc.trainable = False
        model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
        h1 = model.fit(
            X_tr_sc, y_tr_ord, validation_data=(X_va_sc, y_va_ord),
            epochs=warmup_epochs, batch_size=batch_size,
            callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)],
            verbose=0,
        )
        enc.trainable = True
        model.compile(optimizer=keras.optimizers.Adam(2e-4), loss="binary_crossentropy")
        h2 = model.fit(
            X_tr_sc, y_tr_ord, validation_data=(X_va_sc, y_va_ord),
            epochs=epochs, batch_size=batch_size,
            callbacks=[
                callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
                callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=0),
            ],
            verbose=0,
        )
        epochs_run = int(len(h1.history["loss"]) + len(h2.history["loss"]))
    else:
        model = build_fnn_ordinal(X_tr_sc.shape[1], lr=1e-3, dropout_rate=0.3, l2_val=1e-3)
        h = model.fit(
            X_tr_sc, y_tr_ord, validation_data=(X_va_sc, y_va_ord),
            epochs=epochs, batch_size=batch_size,
            callbacks=[
                callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
                callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=0),
            ],
            verbose=0,
        )
        epochs_run = int(len(h.history["loss"]))

    fit_sec = time.time() - ts
    model.save(model_file)

    p_va_3c, score_va = ordinal_outputs_to_probs_and_score(model.predict(X_va_sc, batch_size=2048, verbose=0))
    p_te_3c, score_te = ordinal_outputs_to_probs_and_score(model.predict(X_te_sc, batch_size=2048, verbose=0))

    return eval_ordinal_scores(
        model_name=model_name,
        feature_set_tag=feature_set_tag,
        n_features=X_tr_sc.shape[1],
        model_file=model_file,
        fit_sec=fit_sec,
        scores_cal_src=score_cal,
        y_cal_src=y_cal,
        scores_va=score_va,
        y_va=y_va_cls,
        scores_te=score_te,
        y_te=y_te_cls,
        raw_cutoffs=(2.0 / 3.0, 4.0 / 3.0),
        class_names=class_names,
        n_train=len(y_tr_cls),
        calibration_method="Internal_Holdout20_Train_OrdinalCutoff",
        val_probs=p_va_3c,
        test_probs=p_te_3c,
        extra_fields={"epochs_run": epochs_run, "ae_final_val_mse": ae_final_mse},
    )


# ==============================================================================
# Visualisasi: 5 grafik standar di assets/ + 3 grafik v5 di assets/v5/
# ==============================================================================
def save_training_charts(fnn_histories, tl_histories, best_info, df_res, route_stats_df, agg_df, class_names, block_hours):
    fnn_aug_key = best_info["best_per_model_aug"]["FNN (Keras)"]
    h = fnn_histories.get(fnn_aug_key, fnn_histories.get("Baseline"))
    if h:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=150)
        fig.patch.set_facecolor("#FFFFFF")
        ep = range(1, len(h["loss"]) + 1)
        axes[0].plot(ep, h["loss"], label="Train Loss", color=TOQ_RED, linewidth=2.2, marker="o", markersize=4)
        axes[0].plot(ep, h["val_loss"], label="Val Loss", color=TOQ_BLUE, linewidth=2.2, marker="s", markersize=4)
        axes[0].set_title(f"FNN Scratch Loss ({fnn_aug_key})", fontweight="bold", color=TOQ_DARK)
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Sparse Categorical Crossentropy")
        axes[0].legend(); axes[0].grid(True, linestyle="--", alpha=0.4)

        axes[1].plot(ep, h["accuracy"], label="Train Acc", color=TOQ_RED, linewidth=2.2, marker="o", markersize=4)
        axes[1].plot(ep, h["val_accuracy"], label="Val Acc", color=TOQ_GREEN, linewidth=2.2, marker="s", markersize=4)
        axes[1].axhline(1 / 3, linestyle="--", color=TOQ_DARK, linewidth=1.2, label="Acak (33,3%)")
        axes[1].set_title(f"FNN Scratch Accuracy ({fnn_aug_key})", fontweight="bold", color=TOQ_DARK)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].legend(); axes[1].grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig("assets/fnn_training_curves.png", dpi=150)
        plt.close()

    tl_aug_key = best_info["best_per_model_aug"]["FNN-TL (Transfer Learning)"]
    th = tl_histories.get(tl_aug_key, tl_histories.get("Baseline"))
    if th:
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), dpi=150)
        fig.patch.set_facecolor("#FFFFFF")
        ep_ae = range(1, len(th["ae_loss"]) + 1)
        axes[0].plot(ep_ae, th["ae_loss"], label="Train MSE", color=TOQ_VIOLET, linewidth=2.2, marker="o", markersize=4)
        axes[0].plot(ep_ae, th["ae_val_loss"], label="Val MSE", color=TOQ_ORANGE, linewidth=2.2, marker="s", markersize=4)
        axes[0].set_title(f"Tahap 1: Pretraining AE ({tl_aug_key})", fontweight="bold", fontsize=10, color=TOQ_DARK)
        axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Reconstruction MSE")
        axes[0].legend(); axes[0].grid(True, linestyle="--", alpha=0.4)

        ep_cls = range(1, len(th["loss"]) + 1)
        unfreeze_ep = th["unfreeze_epoch"]
        axes[1].plot(ep_cls, th["loss"], label="Train Loss", color=TOQ_RED, linewidth=2.2, marker="o", markersize=3.5)
        axes[1].plot(ep_cls, th["val_loss"], label="Val Loss", color=TOQ_BLUE, linewidth=2.2, marker="s", markersize=3.5)
        axes[1].axvline(unfreeze_ep + 0.5, linestyle="--", color=TOQ_VIOLET, linewidth=1.6, label="Unfreeze Encoder")
        axes[1].set_title("Tahap 2: Freeze → Fine-Tune Loss", fontweight="bold", fontsize=10, color=TOQ_DARK)
        axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Sparse Categorical Crossentropy")
        axes[1].legend(fontsize=8); axes[1].grid(True, linestyle="--", alpha=0.4)

        axes[2].plot(ep_cls, th["accuracy"], label="Train Acc", color=TOQ_RED, linewidth=2.2, marker="o", markersize=3.5)
        axes[2].plot(ep_cls, th["val_accuracy"], label="Val Acc", color=TOQ_GREEN, linewidth=2.2, marker="s", markersize=3.5)
        axes[2].axvline(unfreeze_ep + 0.5, linestyle="--", color=TOQ_VIOLET, linewidth=1.6, label="Unfreeze Encoder")
        axes[2].axhline(1 / 3, linestyle=":", color=TOQ_DARK, linewidth=1.2, label="Acak (33,3%)")
        axes[2].set_title("Tahap 2: Freeze → Fine-Tune Accuracy", fontweight="bold", fontsize=10, color=TOQ_DARK)
        axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Accuracy")
        axes[2].legend(fontsize=8); axes[2].grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig("assets/tl_training_curves.png", dpi=150)
        plt.close()

    best_model_name = best_info["best_model"]
    best_aug_key = best_info["best_aug_key"]
    best_row = df_res[(df_res["model"] == best_model_name) & (df_res["aug_key"] == best_aug_key)].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    for ax, cm_key, title_txt, cmap in [
        (
            axes[0], "confusion_matrix_test_raw",
            f"Argmax Standar: {best_model_name} ({best_aug_key})\nTest Acc={best_row['raw_test_acc']*100:.2f}% | Macro F1={best_row['raw_test_macro_f1']:.4f}",
            "Blues",
        ),
        (
            axes[1], "confusion_matrix_test",
            f"Kalibrasi Macro F1 (OOF Train): {best_model_name}\nTest Acc={best_row['test_acc']*100:.2f}% | Macro F1={best_row['test_macro_f1']:.4f}",
            "Reds",
        ),
    ]:
        cm = np.array(best_row[cm_key])
        sns.heatmap(
            cm, annot=True, fmt="d", cmap=cmap, cbar=False,
            xticklabels=class_names, yticklabels=class_names, ax=ax,
            linewidths=0.8, linecolor="#E2E8F0",
        )
        ax.set_title(title_txt, fontsize=9.8, fontweight="bold", color=TOQ_DARK)
        ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
    plt.tight_layout()
    plt.savefig("assets/best_model_cm.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(12.2, 4.8), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    models_order = ["Random Forest", "HistGradientBoosting", "FNN (Keras)", "FNN-TL (Transfer Learning)"]
    aug_order = [
        ("Baseline", "Baseline (Tanpa Aug)", TOQ_SLATE),
        ("SMOTE", "SMOTE (Kontinu-Only)", TOQ_BLUE),
        ("SMOTE_Jitter", "SMOTE + Jitter (2x)", TOQ_RED),
    ]
    x = np.arange(len(models_order))
    w = 0.25
    for idx, (ak, al, col) in enumerate(aug_order):
        vals = []
        for m in models_order:
            sub = df_res[(df_res["model"] == m) & (df_res["aug_key"] == ak)]
            vals.append(float(sub.iloc[0]["test_macro_f1"]) if not sub.empty else 0.0)
        bars = ax.bar(x + (idx - 1) * w, vals, width=w, label=al, color=col, edgecolor=TOQ_DARK, linewidth=0.6)
        for b, v in zip(bars, vals):
            if v > 0:
                ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.axhline(1 / 3, linestyle="--", color=TOQ_DARK, linewidth=1.3, label="Tebak Acak (0,333)")
    ax.axhline(0.4884, linestyle=":", color=TOQ_ORANGE, linewidth=1.5, label="v4 HGB (0,488)")
    ax.set_xticks(x)
    ax.set_xticklabels(models_order, fontweight="bold", fontsize=9.5)
    ax.set_ylim(0, min(1.0, max(df_res["test_macro_f1"].max() + 0.12, 0.58)))
    ax.set_ylabel("Test Macro F1-Score (Kalibrasi OOF Train)")
    ax.set_title("Model 71 Fitur (Kompatibel app.py) — Test Macro F1", fontweight="bold", color=TOQ_DARK)
    ax.legend(ncol=3, fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("assets/model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    line_order = [l for l in ["Central", "Harbour", "Western", "Pune"] if l in route_stats_df["Railway_Line"].unique()]
    if not line_order:
        line_order = sorted(route_stats_df["Railway_Line"].unique().tolist())
    ls = route_stats_df.groupby("Railway_Line").agg(
        n_routes=("From_Station", "count"),
        total_pax=("passengers", "sum"),
        avg_pax_route=("passengers", "mean"),
    ).reindex(line_order)
    zero_actual = (
        agg_df.assign(is_zero=(agg_df["Total_Bookings"] == 0).astype(float))
        .groupby("Railway_Line")["is_zero"].mean().reindex(line_order) * 100
    )

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    colors = [LINE_COLORS.get(l, TOQ_BLUE) for l in line_order]
    axes[0].bar(line_order, ls["total_pax"] / 1000, color=colors, edgecolor=TOQ_DARK, linewidth=0.7)
    axes[0].set_title("Total Pax Tahunan per Jalur (ribu)", fontweight="bold", fontsize=10, color=TOQ_DARK)
    for i, (val, nr) in enumerate(zip(ls["total_pax"], ls["n_routes"])):
        axes[0].text(i, val / 1000 + max(0.2, ls["total_pax"].max() / 1000 * 0.03), f"{val/1000:.1f}k\n({nr} rute)", ha="center", fontsize=8, fontweight="bold")
    axes[0].set_ylim(0, max(1.0, (ls["total_pax"] / 1000).max() * 1.28)); axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].bar(line_order, ls["avg_pax_route"] / 1000, color=colors, edgecolor=TOQ_DARK, linewidth=0.7)
    axes[1].set_title("Rata-rata Pax / Rute / Tahun (ribu)", fontweight="bold", fontsize=10, color=TOQ_DARK)
    for i, val in enumerate(ls["avg_pax_route"]):
        axes[1].text(i, val / 1000 + max(0.05, ls["avg_pax_route"].max() / 1000 * 0.03), f"{val/1000:.1f}k", ha="center", fontsize=8, fontweight="bold")
    axes[1].set_ylim(0, max(1.0, (ls["avg_pax_route"] / 1000).max() * 1.25)); axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    axes[2].bar(line_order, zero_actual, color=colors, edgecolor=TOQ_DARK, linewidth=0.7)
    axes[2].set_title(f"Slot Kosong Aktual ({block_hours}h Block, %)", fontweight="bold", fontsize=10, color=TOQ_DARK)
    for i, val in enumerate(zero_actual):
        axes[2].text(i, val + max(0.3, zero_actual.max() * 0.03), f"{val:.2f}%", ha="center", fontsize=8, fontweight="bold")
    axes[2].set_ylim(0, max(5.0, zero_actual.max() * 1.3)); axes[2].grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("assets/route_sparsity_and_share.png", dpi=150)
    plt.close()


def save_v5_charts(v5_results: list[dict], best_71_row: dict, best_v5_row: dict, class_names: list[str]):
    if not v5_results:
        return
    os.makedirs("assets/v5", exist_ok=True)
    df_v5 = pd.DataFrame(v5_results).sort_values("test_macro_f1", ascending=True)
    labels = [f"{r['model']} [{r['feature_set']}]" for _, r in df_v5.iterrows()]
    med_f1 = [float(r["per_class_f1_test"]["Medium"]) for _, r in df_v5.iterrows()]
    med_prec = [float(r["per_class_precision_test"]["Medium"]) for _, r in df_v5.iterrows()]
    med_rec = [float(r["per_class_recall_test"]["Medium"]) for _, r in df_v5.iterrows()]
    ext_pct = [float(r["extreme_error_pct_test"]) for _, r in df_v5.iterrows()]
    w1_pct = [float(r["within_1_class_pct_test"]) for _, r in df_v5.iterrows()]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, max(5.0, len(df_v5) * 0.44)), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    y_pos = np.arange(len(labels))
    bar_cols = [TOQ_RED if "v5_" in r["feature_set"] else TOQ_BLUE for _, r in df_v5.iterrows()]

    axes[0].barh(y_pos, df_v5["test_macro_f1"], color=bar_cols, edgecolor=TOQ_DARK, linewidth=0.5)
    axes[0].axvline(0.4884, linestyle=":", color=TOQ_ORANGE, linewidth=1.4, label="v4 HGB (0,488)")
    for i, v in enumerate(df_v5["test_macro_f1"]):
        axes[0].text(v + 0.004, i, f"{v:.4f}", va="center", fontsize=7.5, fontweight="bold")
    axes[0].set_yticks(y_pos); axes[0].set_yticklabels(labels, fontsize=8)
    axes[0].set_xlim(0, min(1.0, max(df_v5["test_macro_f1"].max() + 0.12, 0.60)))
    axes[0].set_title("Test Macro F1: 71 Fitur (Biru) vs 85 Fitur v5 (Merah)", fontweight="bold", fontsize=10, color=TOQ_DARK)
    axes[0].legend(fontsize=8); axes[0].grid(axis="x", linestyle="--", alpha=0.4)

    axes[1].barh(y_pos, med_f1, color=bar_cols, edgecolor=TOQ_DARK, linewidth=0.5)
    axes[1].axvline(0.3437, linestyle=":", color=TOQ_ORANGE, linewidth=1.4, label="v4 Med F1 (0,344)")
    for i, v in enumerate(med_f1):
        axes[1].text(v + 0.004, i, f"{v:.4f}", va="center", fontsize=7.5, fontweight="bold")
    axes[1].set_yticks(y_pos); axes[1].set_yticklabels([""] * len(labels))
    axes[1].set_xlim(0, min(1.0, max(max(med_f1) + 0.12, 0.50)))
    axes[1].set_title("Test F1 Kelas MEDIUM (Target Perbaikan Utama)", fontweight="bold", fontsize=10, color=TOQ_DARK)
    axes[1].legend(fontsize=8); axes[1].grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("assets/v5/v5_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    for ax, row, tag, cmap in [
        (axes[0], best_71_row, "Terbaik 71 Fitur (app.py)", "Blues"),
        (axes[1], best_v5_row, f"Terbaik v5 / Ordinal ({best_v5_row['feature_set']})", "Reds"),
    ]:
        cm = np.array(row["confusion_matrix_test"])
        med_r = row["per_class_recall_test"]["Medium"] * 100
        sns.heatmap(
            cm, annot=True, fmt="d", cmap=cmap, cbar=False,
            xticklabels=class_names, yticklabels=class_names, ax=ax,
            linewidths=0.8, linecolor="#E2E8F0",
        )
        ax.set_title(
            f"{tag}: {row['model']}\nAcc={row['test_acc']*100:.2f}% | Macro F1={row['test_macro_f1']:.4f} | Med Rec={med_r:.1f}%",
            fontsize=9.2, fontweight="bold", color=TOQ_DARK,
        )
        ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
    plt.tight_layout()
    plt.savefig("assets/v5/v5_best_cm.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(14.0, max(5.0, len(df_v5) * 0.44)), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    h = 0.26
    axes[0].barh(y_pos + h, med_prec, height=h, color=TOQ_BLUE, label="Precision Medium")
    axes[0].barh(y_pos, med_rec, height=h, color=TOQ_GREEN, label="Recall Medium")
    axes[0].barh(y_pos - h, med_f1, height=h, color=TOQ_RED, label="F1 Medium")
    axes[0].set_yticks(y_pos); axes[0].set_yticklabels(labels, fontsize=8)
    axes[0].set_xlim(0, min(1.0, max(max(med_prec), max(med_rec), max(med_f1)) + 0.12))
    axes[0].set_title("Detail Kelas MEDIUM (Precision / Recall / F1)", fontweight="bold", fontsize=10, color=TOQ_DARK)
    axes[0].legend(fontsize=8, loc="lower right"); axes[0].grid(axis="x", linestyle="--", alpha=0.4)

    axes[1].barh(y_pos, ext_pct, color=TOQ_ORANGE, edgecolor=TOQ_DARK, linewidth=0.5, label="Salah Ekstrem (Low↔High %)")
    for i, (ep, w1) in enumerate(zip(ext_pct, w1_pct)):
        axes[1].text(ep + 0.25, i, f"{ep:.1f}%  (≤1 kelas: {w1:.1f}%)", va="center", fontsize=7.3, fontweight="bold")
    axes[1].set_yticks(y_pos); axes[1].set_yticklabels([""] * len(labels))
    axes[1].set_xlim(0, max(max(ext_pct) + 12.0, 20.0))
    axes[1].set_title("Kesalahan Ekstrem Low ↔ High (Lebih Kecil Lebih Baik)", fontweight="bold", fontsize=10, color=TOQ_DARK)
    axes[1].legend(fontsize=8, loc="lower right"); axes[1].grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("assets/v5/v5_medium_focus.png", dpi=150, bbox_inches="tight")
    plt.close()


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="RailForecast v5 (app.py 71-fitur compat + Ordinal + Dynamic Profiles)")
    parser.add_argument("--input", type=str, default="Uts_Data.csv", help="Path ke Uts_Data.csv")
    parser.add_argument("--granularity", choices=["6h", "4h", "1h", "day"], default="6h")
    parser.add_argument("--target-mode", choices=["global", "per_line"], default="global")
    parser.add_argument("--epochs", type=int, default=16, help="Maks epoch FNN Scratch & TL Fine-Tuning")
    parser.add_argument("--ae-epochs", type=int, default=8, help="Epoch pretraining Denoising Autoencoder")
    parser.add_argument("--warmup-epochs", type=int, default=5, help="Epoch frozen warm-up FNN-TL")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--oof-folds", type=int, default=5, help="Jumlah fold OOF Train-only (default: 5)")
    parser.add_argument("--smooth-m", type=float, default=20.0, help="Empirical Bayes smoothing Route×Time/Weekend")
    parser.add_argument("--oof-nn", action="store_true", help="Jalankan K-Fold OOF penuh untuk kalibrasi FNN")
    parser.add_argument("--skip-v5", action="store_true", help="Lewati eksperimen v5 (models/v5/)")
    parser.add_argument("--fast", action="store_true", help="Mode debug cepat (epoch & pohon kecil)")
    parser.add_argument("--output-dir", type=str, default=".")
    args = parser.parse_args()

    if args.fast:
        args.epochs = min(args.epochs, 3)
        args.ae_epochs = min(args.ae_epochs, 2)
        args.warmup_epochs = min(args.warmup_epochs, 2)
        args.oof_folds = min(args.oof_folds, 3)
        rf_n_est = 30
        hgb_cap = 40
        hgbr_max_iter = 60
    else:
        rf_n_est = 150
        hgb_cap = 200
        hgbr_max_iter = 300

    block_hours = GRANULARITY_HOURS[args.granularity]
    n_blocks = 24 // block_hours
    block_labels = format_block_labels(block_hours)

    dirs = ["models", "data", "assets"]
    if not args.skip_v5:
        dirs += ["models/v5", "assets/v5"]
    for sub in dirs:
        os.makedirs(os.path.join(args.output_dir, sub), exist_ok=True)
    input_abs = os.path.abspath(args.input)
    orig_cwd = os.getcwd()
    os.chdir(args.output_dir)

    try:
        t0_all = time.time()
        print(f"[1/7] Membaca dataset: {args.input}")
        df = pd.read_csv(input_abs)
        raw_cols_list = list(df.columns)
        try:
            df["Date_dt"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
        except ValueError:
            df["Date_dt"] = pd.to_datetime(df["Date"])
        try:
            df["Hour"] = pd.to_datetime(df["Time"], format="%H:%M:%S").dt.hour
        except ValueError:
            df["Hour"] = pd.to_datetime(df["Time"]).dt.hour

        df["DayOfWeek"] = df["Date_dt"].dt.dayofweek
        df["DayName"] = df["Date_dt"].dt.day_name()
        df["DayOfMonth"] = df["Date_dt"].dt.day
        df["DayOfYear"] = df["Date_dt"].dt.dayofyear
        df["MonthNum"] = df["Date_dt"].dt.month
        if "Month" not in df.columns:
            df["Month"] = df["Date_dt"].dt.strftime("%b")
        if "Week" not in df.columns:
            df["Week"] = df["Date_dt"].dt.isocalendar().week.astype(int)
        df["Time_Block"] = (df["Hour"] // block_hours).astype(int)
        df["Fare_Per_Pax"] = (df["Total_Fare"] / df["Passengers"].clip(lower=1)).astype(np.float32)

        df["is_Single"] = (df["Ticket_Type"] == "Single").astype(np.float32)
        df["is_Return"] = (df["Ticket_Type"] == "Return").astype(np.float32)
        df["is_Monthly"] = (df["Ticket_Type"] == "Monthly Pass").astype(np.float32)
        df["is_Paperless"] = (df["Booking_Mode"] == "Paperless").astype(np.float32)
        df["is_UPI"] = (df["Payment_Type"] == "UPI").astype(np.float32)
        df["is_Cash"] = (df["Payment_Type"] == "Cash").astype(np.float32)
        df["is_Wallet"] = (df["Payment_Type"] == "Wallet").astype(np.float32)
        df["is_Credit"] = (df["Payment_Type"] == "Credit Card").astype(np.float32)
        df["is_Debit"] = (df["Payment_Type"] == "Debit Card").astype(np.float32)

        lines = sorted(df["Railway_Line"].astype(str).unique().tolist())
        from_stations = sorted(df["From_Station"].astype(str).unique().tolist())
        to_stations = sorted(df["To_Station"].astype(str).unique().tolist())
        cities = sorted(df["City"].astype(str).unique().tolist())

        print("[2/7] Menyimpan tabel EDA ke data/...")
        df.groupby(["Hour", "Railway_Line"]).agg(
            bookings=("Booking_ID", "count"), passengers=("Passengers", "sum"), revenue=("Total_Fare", "sum")
        ).reset_index().to_csv("data/eda_hourly.csv", index=False)

        df.groupby(["MonthNum", "Month", "Railway_Line"]).agg(
            bookings=("Booking_ID", "count"), passengers=("Passengers", "sum"), revenue=("Total_Fare", "sum")
        ).reset_index().sort_values(["MonthNum", "Railway_Line"]).to_csv("data/eda_monthly.csv", index=False)

        df.groupby(["DayOfWeek", "DayName", "Railway_Line"]).agg(
            bookings=("Booking_ID", "count"), passengers=("Passengers", "sum"), revenue=("Total_Fare", "sum")
        ).reset_index().sort_values(["DayOfWeek", "Railway_Line"]).to_csv("data/eda_dow.csv", index=False)

        route_stats = df.groupby(["From_Station", "To_Station", "Railway_Line", "City"]).agg(
            bookings=("Booking_ID", "count"),
            passengers=("Passengers", "sum"),
            revenue=("Total_Fare", "sum"),
            avg_group_size=("Passengers", "mean"),
            avg_fare_per_pax=("Fare_Per_Pax", "mean"),
            pct_paperless=("is_Paperless", "mean"),
            pct_single=("is_Single", "mean"),
            pct_return=("is_Return", "mean"),
            pct_monthly=("is_Monthly", "mean"),
        ).reset_index().sort_values("passengers", ascending=False)
        route_stats.to_csv("data/eda_routes.csv", index=False)

        df.groupby(["Ticket_Type", "Booking_Mode", "Payment_Type"]).agg(
            bookings=("Booking_ID", "count"), passengers=("Passengers", "sum"), revenue=("Total_Fare", "sum")
        ).reset_index().to_csv("data/eda_ticket_pay.csv", index=False)

        df.groupby(["Ticket_Type", "Passengers", "Total_Fare"]).agg(
            bookings=("Booking_ID", "count")
        ).reset_index().to_csv("data/eda_fare_dist.csv", index=False)

        df.groupby(["Railway_Line", "Booking_Mode"]).agg(
            bookings=("Booking_ID", "count"), passengers=("Passengers", "sum"), revenue=("Total_Fare", "sum")
        ).reset_index().to_csv("data/eda_booking_mode.csv", index=False)

        print(f"[3/7] Membangun Full Grid (Date × {args.granularity} block × {len(route_stats)} rute)...")
        all_dates = pd.DataFrame({"Date_dt": np.sort(df["Date_dt"].unique())})
        all_dates["MonthNum"] = all_dates["Date_dt"].dt.month
        all_dates["DayOfMonth"] = all_dates["Date_dt"].dt.day
        all_dates["DayOfWeek"] = all_dates["Date_dt"].dt.dayofweek
        all_dates["DayOfYear"] = all_dates["Date_dt"].dt.dayofyear
        all_dates["Week"] = all_dates["Date_dt"].dt.isocalendar().week.astype(int)
        all_dates["Date"] = all_dates["Date_dt"].dt.strftime("%Y-%m-%d")

        blocks_df = pd.DataFrame({"Time_Block": np.arange(n_blocks, dtype=np.int32)})
        routes_key = route_stats[["City", "Railway_Line", "From_Station", "To_Station"]].reset_index(drop=True)
        grid = all_dates.assign(_k=1).merge(blocks_df.assign(_k=1), on="_k").merge(routes_key.assign(_k=1), on="_k").drop(columns=["_k"])

        obs = df.groupby(["Date_dt", "Time_Block", "City", "Railway_Line", "From_Station", "To_Station"]).agg(
            Total_Passengers=("Passengers", "sum"),
            Total_Bookings=("Booking_ID", "count"),
            Total_Revenue=("Total_Fare", "sum"),
        ).reset_index()

        agg = grid.merge(obs, on=["Date_dt", "Time_Block", "City", "Railway_Line", "From_Station", "To_Station"], how="left").reset_index(drop=True)
        for c in ["Total_Passengers", "Total_Bookings", "Total_Revenue"]:
            agg[c] = agg[c].fillna(0).astype(np.int32)

        zero_pct = float((agg["Total_Bookings"] == 0).mean() * 100)
        print(f"      Total baris grid: {len(agg):,} | Slot kosong: {zero_pct:.2f}%")

        # Split PERTAMA (64% Train / 16% Val / 20% Test, stratified per Railway_Line)
        train_val_idx, test_idx = train_test_split(
            agg.index, test_size=0.20, random_state=SEED, shuffle=True, stratify=agg["Railway_Line"]
        )
        train_idx, val_idx = train_test_split(
            train_val_idx, test_size=0.20, random_state=SEED, shuffle=True, stratify=agg.loc[train_val_idx, "Railway_Line"]
        )
        tr_idx_arr = np.asarray(train_idx)
        va_idx_arr = np.asarray(val_idx)
        te_idx_arr = np.asarray(test_idx)

        class_names = ["Low", "Medium", "High"]
        g_t1, g_t2 = agg.loc[tr_idx_arr, "Total_Passengers"].quantile([1 / 3, 2 / 3]).values
        thresholds_global = {"low_max": int(round(g_t1)), "medium_max": int(round(g_t2))}
        thresholds_per_line = {}

        if args.target_mode == "per_line":
            y_all = np.zeros(len(agg), dtype=np.int32)
            for ln in lines:
                tr_mask_ln = agg.index.isin(tr_idx_arr) & (agg["Railway_Line"] == ln)
                t1_l, t2_l = agg.loc[tr_mask_ln, "Total_Passengers"].quantile([1 / 3, 2 / 3]).values
                t1_l_i, t2_l_i = int(round(t1_l)), int(round(t2_l))
                if t2_l_i <= t1_l_i:
                    t2_l_i = t1_l_i + 1
                thresholds_per_line[ln] = {"low_max": t1_l_i, "medium_max": t2_l_i}
                ln_mask = (agg["Railway_Line"] == ln).values
                pax_ln = agg.loc[ln_mask, "Total_Passengers"].values
                y_all[ln_mask] = np.where(pax_ln <= t1_l_i, 0, np.where(pax_ln <= t2_l_i, 1, 2)).astype(np.int32)
            agg["Demand_Class"] = y_all
            print("      Threshold tertil per-jalur (train-only):", thresholds_per_line)
            tertile_raw = (float(g_t1), float(g_t2))
        else:
            t1_i, t2_i = thresholds_global["low_max"], thresholds_global["medium_max"]
            if t2_i <= t1_i:
                t2_i = t1_i + 1
                thresholds_global["medium_max"] = t2_i
            agg["Demand_Class"] = np.where(
                agg["Total_Passengers"] <= t1_i, 0,
                np.where(agg["Total_Passengers"] <= t2_i, 1, 2)
            ).astype(np.int32)
            print("      Threshold tertil global (train-only):", thresholds_global)
            tertile_raw = (float(t1_i), float(t2_i))

        agg["Demand_Label"] = agg["Demand_Class"].map({0: "Low", 1: "Medium", 2: "High"})
        agg_export_cols = [
            "Date", "MonthNum", "DayOfMonth", "DayOfWeek", "DayOfYear", "Week",
            "Time_Block", "Railway_Line", "City", "From_Station", "To_Station",
            "Total_Passengers", "Total_Bookings", "Total_Revenue",
            "Demand_Class", "Demand_Label",
        ]
        agg[agg_export_cols].to_csv("data/agg_demand.csv", index=False)

        pax_all = agg["Total_Passengers"].values.astype(np.float32)
        y_all = agg["Demand_Class"].values.astype(np.int32)
        y_tr_pax, y_va_pax, y_te_pax = pax_all[tr_idx_arr], pax_all[va_idx_arr], pax_all[te_idx_arr]
        y_tr_raw, y_va, y_te = y_all[tr_idx_arr], y_all[va_idx_arr], y_all[te_idx_arr]

        print("      Menghitung profil historis rute 15 kolom (train-only, exact 71 fitur app.py)...")
        prof_df, route_profiles_dict, global_fallback_dict = compute_train_route_profiles(df, agg, tr_idx_arr)
        X_all, FEATURES, CONT_IDX = build_feature_matrix(
            agg, prof_df, global_fallback_dict, lines, from_stations, to_stations, n_blocks, block_hours
        )
        X_tr_raw, X_va_raw, X_te_raw = X_all[tr_idx_arr], X_all[va_idx_arr], X_all[te_idx_arr]

        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr_raw).astype(np.float32)
        X_va_sc = scaler.transform(X_va_raw).astype(np.float32)
        X_te_sc = scaler.transform(X_te_raw).astype(np.float32)
        joblib.dump(scaler, "models/scaler.pkl")

        print(f"[4/7] Augmentasi train-only (SMOTE kontinu-only & SMOTE+Jitter 2x) | n_fitur_app={len(FEATURES)}...")
        t_aug = time.time()
        X_tr_smote, y_tr_smote, X_tr_sj, y_tr_sj = make_smote_jitter(X_tr_sc, y_tr_raw, CONT_IDX, k=5, seed=SEED)
        print(f"      Selesai ({time.time()-t_aug:.1f}s) -> Raw: {len(y_tr_raw):,} | SMOTE: {len(y_tr_smote):,} | SMOTE+Jitter: {len(y_tr_sj):,}")

        train_sets = [
            ("Baseline", "Baseline (Tanpa Aug)", X_tr_sc, y_tr_raw),
            ("SMOTE", "SMOTE (Balancing)", X_tr_smote, y_tr_smote),
            ("SMOTE_Jitter", "SMOTE + Jitter (2x)", X_tr_sj, y_tr_sj),
        ]

        # ======================================================================
        # [5/7] 12 Model Klasifikasi EXACT 71 FITUR (folder models/ — murni app.py)
        # ======================================================================
        print("[5/7] Melatih 12 model klasik 71 fitur (models/ — murni kompatibel app.py)...")
        results = []
        fnn_histories = {}
        tl_histories = {}
        calibration_by_file = {}

        for aug_key, aug_label, X_tr, y_tr in train_sets:
            # 1. Random Forest
            ts = time.time()
            rf_oof_k = args.oof_folds if aug_key == "Baseline" else min(args.oof_folds, 3)
            oof_rf = get_oof_probs_tree(
                "rf", X_tr_sc, y_tr_raw, aug_key, CONT_IDX,
                n_splits=rf_oof_k, rf_n_estimators=rf_n_est, seed=SEED
            )
            rf = RandomForestClassifier(
                n_estimators=rf_n_est, max_depth=10, min_samples_leaf=25, random_state=SEED, n_jobs=-1
            )
            rf.fit(X_tr, y_tr)
            rf_sec = time.time() - ts
            rf_name = f"rf_{aug_key}.pkl"
            joblib.dump(rf, f"models/{rf_name}")
            res_rf = eval_probs(
                "Random Forest", aug_key, aug_label, len(y_tr), rf_sec,
                rf.predict_proba(X_tr), y_tr, oof_rf, y_tr_raw,
                rf.predict_proba(X_va_sc), y_va, rf.predict_proba(X_te_sc), y_te,
                class_names, calibration_method=f"{rf_oof_k}Fold_OOF_Train_MacroF1",
            )
            calibration_by_file[rf_name] = {"multipliers": res_rf["macro_f1_multipliers"]}
            results.append(res_rf)
            print(f"      [RF     | {aug_key:12s}] {rf_sec:5.1f}s | Val F1={res_rf['val_macro_f1']:.4f} | Test F1={res_rf['test_macro_f1']:.4f} | Med F1={res_rf['per_class_f1_test']['Medium']:.4f}")

            # 2. HistGradientBoosting (Bugfix early stopping bebas jitter-twin!)
            ts = time.time()
            best_it = find_best_hgb_iter(X_tr_sc, y_tr_raw, aug_key, CONT_IDX, max_iter=hgb_cap, patience=12, seed=SEED)
            oof_hgb = get_oof_probs_tree(
                "hgb", X_tr_sc, y_tr_raw, aug_key, CONT_IDX,
                n_splits=args.oof_folds, hgb_max_iter=best_it, seed=SEED
            )
            hgb = HistGradientBoostingClassifier(
                max_iter=best_it, learning_rate=0.05, max_depth=6, min_samples_leaf=40,
                l2_regularization=1.0, early_stopping=False, random_state=SEED
            )
            hgb.fit(X_tr, y_tr)
            hgb_sec = time.time() - ts
            hgb_name = f"hgb_{aug_key}.pkl"
            joblib.dump(hgb, f"models/{hgb_name}")
            res_hgb = eval_probs(
                "HistGradientBoosting", aug_key, aug_label, len(y_tr), hgb_sec,
                hgb.predict_proba(X_tr), y_tr, oof_hgb, y_tr_raw,
                hgb.predict_proba(X_va_sc), y_va, hgb.predict_proba(X_te_sc), y_te,
                class_names, calibration_method=f"{args.oof_folds}Fold_OOF_Train_MacroF1",
            )
            res_hgb["n_iter_actual"] = int(hgb.n_iter_)
            calibration_by_file[hgb_name] = {"multipliers": res_hgb["macro_f1_multipliers"]}
            results.append(res_hgb)
            print(f"      [HGB    | {aug_key:12s}] {hgb_sec:5.1f}s | iter={best_it:3d} | Val F1={res_hgb['val_macro_f1']:.4f} | Test F1={res_hgb['test_macro_f1']:.4f} | Med F1={res_hgb['per_class_f1_test']['Medium']:.4f}")

            # 3. FNN (Keras) — From Scratch
            ts = time.time()
            p_cal_fnn, y_cal_fnn, cal_m_fnn = get_cal_probs_fnn(
                X_tr_sc, y_tr_raw, aug_key, CONT_IDX,
                epochs=args.epochs, batch_size=args.batch_size,
                oof_nn=args.oof_nn, n_splits=min(args.oof_folds, 3), seed=SEED
            )
            tf.keras.utils.set_random_seed(SEED)
            fnn = build_fnn_scratch(X_tr.shape[1], num_classes=3, lr=1e-3, dropout_rate=0.3, l2_val=1e-3)
            hist = fnn.fit(
                X_tr, y_tr, validation_data=(X_va_sc, y_va),
                epochs=args.epochs, batch_size=args.batch_size,
                callbacks=[
                    callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
                    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=0),
                ],
                verbose=0,
            )
            fnn_sec = time.time() - ts
            fnn_name = f"fnn_{aug_key}.keras"
            fnn.save(f"models/{fnn_name}")
            fnn_histories[aug_key] = {k: [round(float(v), 5) for v in vals] for k, vals in hist.history.items()}
            res_fnn = eval_probs(
                "FNN (Keras)", aug_key, aug_label, len(y_tr), fnn_sec,
                fnn.predict(X_tr, batch_size=2048, verbose=0), y_tr, p_cal_fnn, y_cal_fnn,
                fnn.predict(X_va_sc, batch_size=2048, verbose=0), y_va,
                fnn.predict(X_te_sc, batch_size=2048, verbose=0), y_te,
                class_names, calibration_method=cal_m_fnn,
            )
            res_fnn["epochs_run"] = int(len(hist.history["loss"]))
            calibration_by_file[fnn_name] = {"multipliers": res_fnn["macro_f1_multipliers"]}
            results.append(res_fnn)
            print(f"      [FNN    | {aug_key:12s}] {fnn_sec:5.1f}s | Val F1={res_fnn['val_macro_f1']:.4f} | Test F1={res_fnn['test_macro_f1']:.4f} | Med F1={res_fnn['per_class_f1_test']['Medium']:.4f}")

            # 4. FNN-TL (Transfer Learning: Denoising AE -> Freeze Warm-Up -> Fine-Tune)
            ts = time.time()
            p_cal_tl, y_cal_tl, cal_m_tl = get_cal_probs_fnn_tl(
                X_tr_sc, y_tr_raw, aug_key, CONT_IDX,
                ae_epochs=args.ae_epochs, warmup_epochs=args.warmup_epochs,
                epochs=args.epochs, batch_size=args.batch_size, seed=SEED
            )
            tf.keras.utils.set_random_seed(SEED + 100)
            encoder, ae = build_denoising_autoencoder(X_tr.shape[1], noise_std=0.05, l2_val=1e-4)
            ae_hist = ae.fit(
                X_tr, X_tr, validation_data=(X_va_sc, X_va_sc),
                epochs=args.ae_epochs, batch_size=args.batch_size,
                callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)],
                verbose=0,
            )
            encoder.save(f"models/encoder_{aug_key}.keras")
            fnn_tl = build_fnn_tl_from_encoder(encoder, X_tr.shape[1], num_classes=3)
            encoder.trainable = False
            fnn_tl.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
            h_warm = fnn_tl.fit(
                X_tr, y_tr, validation_data=(X_va_sc, y_va),
                epochs=args.warmup_epochs, batch_size=args.batch_size,
                callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)],
                verbose=0,
            )
            unfreeze_ep = len(h_warm.history["loss"])
            encoder.trainable = True
            fnn_tl.compile(optimizer=keras.optimizers.Adam(2e-4), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
            h_fine = fnn_tl.fit(
                X_tr, y_tr, validation_data=(X_va_sc, y_va),
                epochs=args.epochs, batch_size=args.batch_size,
                callbacks=[
                    callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
                    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=0),
                ],
                verbose=0,
            )
            tl_sec = time.time() - ts
            tl_name = f"fnn_tl_{aug_key}.keras"
            fnn_tl.save(f"models/{tl_name}")
            tl_histories[aug_key] = {
                "ae_loss": [round(float(v), 5) for v in ae_hist.history["loss"]],
                "ae_val_loss": [round(float(v), 5) for v in ae_hist.history["val_loss"]],
                "unfreeze_epoch": int(unfreeze_ep),
                "loss": [round(float(v), 5) for v in (h_warm.history["loss"] + h_fine.history["loss"])],
                "val_loss": [round(float(v), 5) for v in (h_warm.history["val_loss"] + h_fine.history["val_loss"])],
                "accuracy": [round(float(v), 5) for v in (h_warm.history["accuracy"] + h_fine.history["accuracy"])],
                "val_accuracy": [round(float(v), 5) for v in (h_warm.history["val_accuracy"] + h_fine.history["val_accuracy"])],
            }
            res_tl = eval_probs(
                "FNN-TL (Transfer Learning)", aug_key, aug_label, len(y_tr), tl_sec,
                fnn_tl.predict(X_tr, batch_size=2048, verbose=0), y_tr, p_cal_tl, y_cal_tl,
                fnn_tl.predict(X_va_sc, batch_size=2048, verbose=0), y_va,
                fnn_tl.predict(X_te_sc, batch_size=2048, verbose=0), y_te,
                class_names, calibration_method=cal_m_tl,
            )
            res_tl["epochs_run"] = int(unfreeze_ep + len(h_fine.history["loss"]))
            res_tl["ae_final_val_mse"] = round(float(min(ae_hist.history["val_loss"])), 5)
            calibration_by_file[tl_name] = {"multipliers": res_tl["macro_f1_multipliers"]}
            results.append(res_tl)
            print(f"      [FNN-TL | {aug_key:12s}] {tl_sec:5.1f}s | Val F1={res_tl['val_macro_f1']:.4f} | Test F1={res_tl['test_macro_f1']:.4f} | Med F1={res_tl['per_class_f1_test']['Medium']:.4f}")

        df_res = pd.DataFrame(results)
        df_res["overfit_gap_pct"] = ((df_res["train_acc"] - df_res["val_acc"]) * 100).round(2)

        best_row = df_res.sort_values(["val_macro_f1", "val_logloss"], ascending=[False, True]).iloc[0]
        all_arch = ["FNN-TL (Transfer Learning)", "FNN (Keras)", "HistGradientBoosting", "Random Forest"]
        prefix_map = {
            "FNN-TL (Transfer Learning)": ("fnn_tl_", ".keras"),
            "FNN (Keras)": ("fnn_", ".keras"),
            "HistGradientBoosting": ("hgb_", ".pkl"),
            "Random Forest": ("rf_", ".pkl"),
        }
        aug_only = df_res[df_res["aug_key"] != "Baseline"]
        best_per_model, file_map, mult_map = {}, {}, {}
        for m in all_arch:
            row_m = aug_only[aug_only["model"] == m].sort_values(["val_macro_f1", "val_logloss"], ascending=[False, True]).iloc[0]
            if m == best_row["model"] and best_row["aug_key"] == "Baseline":
                row_m = best_row
            ak = str(row_m["aug_key"])
            pre, ext = prefix_map[m]
            best_per_model[m] = ak
            file_map[m] = f"{pre}{ak}{ext}"
            mult_map[m] = row_m["macro_f1_multipliers"]

        best_model_name = str(best_row["model"])
        pre_b, ext_b = prefix_map[best_model_name]
        best_model_file = f"{pre_b}{best_row['aug_key']}{ext_b}"
        calibration_by_file["best"] = {"multipliers": best_row["macro_f1_multipliers"]}

        se_acc = math.sqrt((1 / 3) * (2 / 3) / len(y_te))
        station_catalog = {}
        for (city, ln), g in route_stats.groupby(["City", "Railway_Line"]):
            station_catalog.setdefault(city, {})[ln] = {
                "from_stations": sorted(g["From_Station"].unique().tolist()),
                "pairs": sorted(g[["From_Station", "To_Station"]].values.tolist()),
            }

        # ======================================================================
        # [6/7] Eksperimen Ordinal (71f) & Profil Dinamis v5 (85f) di models/v5/
        # ======================================================================
        v5_results = []
        v5_best_info = None
        best_v5_row = None
        n_v5_features = len(FEATURES) + len(V5_DYNAMIC_COLS)

        if not args.skip_v5:
            print(f"\n[6/7] Melatih Regresi Ordinal (71f) & Suite Profil Dinamis v5 ({n_v5_features}f) -> models/v5/ ...")
            best_71_dict = best_row.replace({np.nan: None}).to_dict()
            best_71_entry = {
                **best_71_dict,
                "feature_set": f"app_{len(FEATURES)}f",
                "n_features": int(len(FEATURES)),
                "model_type": "multiclass_calibrated",
                "model_file": f"models/{best_model_file}",
                "val_mae_pax": None, "test_mae_pax": None,
                "val_rmse_pax": None, "test_rmse_pax": None,
            }
            v5_results.append(best_71_entry)

            # --- B. Regresi & Klasifikasi Ordinal (71 fitur) ---
            res_o71_sq, _ = train_eval_hgbr_ordinal(
                "HGBR-Ordinal (log1p sq)", f"ord_{len(FEATURES)}f", "models/v5/hgbr_ordinal_71_sq.pkl",
                X_tr_sc, y_tr_pax, y_tr_raw, X_va_sc, y_va_pax, y_va, X_te_sc, y_te_pax, y_te,
                tertile_raw=tertile_raw, class_names=class_names,
                loss="squared_error", use_log1p=True, n_splits=args.oof_folds, max_iter=hgbr_max_iter, seed=SEED,
            )
            v5_results.append(res_o71_sq)
            print(f"      [HGBR-Ord-SQ   | 71f] {res_o71_sq['fit_sec']:5.1f}s | Val F1={res_o71_sq['val_macro_f1']:.4f} | Test F1={res_o71_sq['test_macro_f1']:.4f} | Med F1={res_o71_sq['per_class_f1_test']['Medium']:.4f} | Ext={res_o71_sq['extreme_error_pct_test']:.1f}%")

            res_o71_poi, _ = train_eval_hgbr_ordinal(
                "HGBR-Ordinal (poisson)", f"ord_{len(FEATURES)}f", "models/v5/hgbr_ordinal_71_poisson.pkl",
                X_tr_sc, y_tr_pax, y_tr_raw, X_va_sc, y_va_pax, y_va, X_te_sc, y_te_pax, y_te,
                tertile_raw=tertile_raw, class_names=class_names,
                loss="poisson", use_log1p=False, n_splits=args.oof_folds, max_iter=hgbr_max_iter, seed=SEED,
            )
            v5_results.append(res_o71_poi)
            print(f"      [HGBR-Ord-POI  | 71f] {res_o71_poi['fit_sec']:5.1f}s | Val F1={res_o71_poi['val_macro_f1']:.4f} | Test F1={res_o71_poi['test_macro_f1']:.4f} | Med F1={res_o71_poi['per_class_f1_test']['Medium']:.4f} | Ext={res_o71_poi['extreme_error_pct_test']:.1f}%")

            res_fnno_71 = train_eval_fnn_ordinal(
                "FNN-Ordinal (BCE)", f"ord_{len(FEATURES)}f", "models/v5/fnn_ordinal_71.keras",
                X_tr_sc, y_tr_raw, X_va_sc, y_va, X_te_sc, y_te, class_names,
                epochs=args.epochs, batch_size=args.batch_size, use_tl=False, seed=SEED,
            )
            v5_results.append(res_fnno_71)
            print(f"      [FNN-Ord       | 71f] {res_fnno_71['fit_sec']:5.1f}s | Val F1={res_fnno_71['val_macro_f1']:.4f} | Test F1={res_fnno_71['test_macro_f1']:.4f} | Med F1={res_fnno_71['per_class_f1_test']['Medium']:.4f} | Ext={res_fnno_71['extreme_error_pct_test']:.1f}%")

            # --- C. Fitur Dinamis v5 (Route×Time_Block, Route×Is_Weekend, + Kuantil Train-Only Nested OOF) ---
            print(f"      Membangun 14 fitur dinamis v5 via Nested {args.oof_folds}-Fold OOF (smooth_m={args.smooth_m})...")
            t_dyn = time.time()
            tr_dyn, va_dyn, te_dyn, dyn_tables_dict = build_dynamic_features_oof_and_eval(
                agg, tr_idx_arr, va_idx_arr, te_idx_arr,
                n_splits=args.oof_folds, smooth_m=args.smooth_m, seed=SEED,
            )
            X_tr_v5_raw = np.hstack([X_tr_raw, tr_dyn]).astype(np.float32)
            X_va_v5_raw = np.hstack([X_va_raw, va_dyn]).astype(np.float32)
            X_te_v5_raw = np.hstack([X_te_raw, te_dyn]).astype(np.float32)
            FEATURES_V5 = FEATURES + V5_DYNAMIC_COLS
            CONT_IDX_V5 = CONT_IDX + list(range(len(FEATURES), len(FEATURES_V5)))

            scaler_v5 = StandardScaler()
            X_tr_v5_sc = scaler_v5.fit_transform(X_tr_v5_raw).astype(np.float32)
            X_va_v5_sc = scaler_v5.transform(X_va_v5_raw).astype(np.float32)
            X_te_v5_sc = scaler_v5.transform(X_te_v5_raw).astype(np.float32)
            joblib.dump(scaler_v5, "models/v5/scaler_v5.pkl")
            print(f"      Profil dinamis v5 selesai ({time.time()-t_dyn:.1f}s) -> shape Train={X_tr_v5_sc.shape}")

            # 1) RF v5
            ts = time.time()
            oof_rf_v5 = get_oof_probs_tree(
                "rf", X_tr_v5_sc, y_tr_raw, "Baseline", CONT_IDX_V5,
                n_splits=args.oof_folds, rf_n_estimators=rf_n_est, seed=SEED + 10
            )
            rf_v5 = RandomForestClassifier(
                n_estimators=rf_n_est, max_depth=10, min_samples_leaf=25, random_state=SEED, n_jobs=-1
            )
            rf_v5.fit(X_tr_v5_sc, y_tr_raw)
            joblib.dump(rf_v5, "models/v5/rf_clf_v5.pkl")
            res_rf_v5 = eval_probs(
                "RF (v5)", f"v5_{n_v5_features}f", "Train-Only Dynamic Profiles", len(y_tr_raw), time.time() - ts,
                rf_v5.predict_proba(X_tr_v5_sc), y_tr_raw, oof_rf_v5, y_tr_raw,
                rf_v5.predict_proba(X_va_v5_sc), y_va, rf_v5.predict_proba(X_te_v5_sc), y_te,
                class_names, calibration_method=f"{args.oof_folds}Fold_OOF_Train_MacroF1",
            )
            res_rf_v5.update({"feature_set": f"v5_{n_v5_features}f", "n_features": n_v5_features, "model_type": "multiclass_calibrated", "model_file": "models/v5/rf_clf_v5.pkl", "overfit_gap_pct": round((res_rf_v5["train_acc"] - res_rf_v5["val_acc"]) * 100, 2), "val_mae_pax": None, "test_mae_pax": None, "val_rmse_pax": None, "test_rmse_pax": None})
            v5_results.append(res_rf_v5)
            print(f"      [RF-Clf        | {n_v5_features}f] {res_rf_v5['fit_sec']:5.1f}s | Val F1={res_rf_v5['val_macro_f1']:.4f} | Test F1={res_rf_v5['test_macro_f1']:.4f} | Med F1={res_rf_v5['per_class_f1_test']['Medium']:.4f} | Ext={res_rf_v5['extreme_error_pct_test']:.1f}%")

            # 2) HGB v5 (unweighted)
            ts = time.time()
            best_it_v5 = find_best_hgb_iter(X_tr_v5_sc, y_tr_raw, "Baseline", CONT_IDX_V5, max_iter=hgb_cap, patience=12, seed=SEED)
            oof_hgb_v5 = get_oof_probs_tree(
                "hgb", X_tr_v5_sc, y_tr_raw, "Baseline", CONT_IDX_V5,
                n_splits=args.oof_folds, hgb_max_iter=best_it_v5, seed=SEED + 10
            )
            hgb_v5 = HistGradientBoostingClassifier(
                max_iter=best_it_v5, learning_rate=0.05, max_depth=6, min_samples_leaf=40,
                l2_regularization=1.0, early_stopping=False, random_state=SEED
            )
            hgb_v5.fit(X_tr_v5_sc, y_tr_raw)
            joblib.dump(hgb_v5, "models/v5/hgb_clf_v5.pkl")
            res_hgb_v5 = eval_probs(
                "HGB (v5)", f"v5_{n_v5_features}f", "Train-Only Dynamic Profiles", len(y_tr_raw), time.time() - ts,
                hgb_v5.predict_proba(X_tr_v5_sc), y_tr_raw, oof_hgb_v5, y_tr_raw,
                hgb_v5.predict_proba(X_va_v5_sc), y_va, hgb_v5.predict_proba(X_te_v5_sc), y_te,
                class_names, calibration_method=f"{args.oof_folds}Fold_OOF_Train_MacroF1",
            )
            res_hgb_v5.update({"feature_set": f"v5_{n_v5_features}f", "n_features": n_v5_features, "model_type": "multiclass_calibrated", "model_file": "models/v5/hgb_clf_v5.pkl", "n_iter_actual": int(hgb_v5.n_iter_), "overfit_gap_pct": round((res_hgb_v5["train_acc"] - res_hgb_v5["val_acc"]) * 100, 2), "val_mae_pax": None, "test_mae_pax": None, "val_rmse_pax": None, "test_rmse_pax": None})
            v5_results.append(res_hgb_v5)
            print(f"      [HGB-Clf       | {n_v5_features}f] {res_hgb_v5['fit_sec']:5.1f}s | Val F1={res_hgb_v5['val_macro_f1']:.4f} | Test F1={res_hgb_v5['test_macro_f1']:.4f} | Med F1={res_hgb_v5['per_class_f1_test']['Medium']:.4f} | Ext={res_hgb_v5['extreme_error_pct_test']:.1f}%")

            # 3) HGB v5 (class_weight="balanced")
            ts = time.time()
            best_it_v5b = find_best_hgb_iter(X_tr_v5_sc, y_tr_raw, "Baseline", CONT_IDX_V5, max_iter=hgb_cap, patience=12, class_weight="balanced", seed=SEED)
            oof_hgb_v5b = get_oof_probs_tree(
                "hgb", X_tr_v5_sc, y_tr_raw, "Baseline", CONT_IDX_V5,
                n_splits=args.oof_folds, hgb_max_iter=best_it_v5b, class_weight="balanced", seed=SEED + 20
            )
            hgb_v5b = HistGradientBoostingClassifier(
                max_iter=best_it_v5b, learning_rate=0.05, max_depth=6, min_samples_leaf=40,
                l2_regularization=1.0, early_stopping=False, class_weight="balanced", random_state=SEED
            )
            hgb_v5b.fit(X_tr_v5_sc, y_tr_raw)
            joblib.dump(hgb_v5b, "models/v5/hgb_clf_v5_bal.pkl")
            res_hgb_v5b = eval_probs(
                "HGB (v5 Balanced)", f"v5_{n_v5_features}f", "Dynamic Profiles + Balanced", len(y_tr_raw), time.time() - ts,
                hgb_v5b.predict_proba(X_tr_v5_sc), y_tr_raw, oof_hgb_v5b, y_tr_raw,
                hgb_v5b.predict_proba(X_va_v5_sc), y_va, hgb_v5b.predict_proba(X_te_v5_sc), y_te,
                class_names, calibration_method=f"{args.oof_folds}Fold_OOF_Train_MacroF1_BalancedWeight",
            )
            res_hgb_v5b.update({"feature_set": f"v5_{n_v5_features}f", "n_features": n_v5_features, "model_type": "multiclass_balanced", "model_file": "models/v5/hgb_clf_v5_bal.pkl", "n_iter_actual": int(hgb_v5b.n_iter_), "overfit_gap_pct": round((res_hgb_v5b["train_acc"] - res_hgb_v5b["val_acc"]) * 100, 2), "val_mae_pax": None, "test_mae_pax": None, "val_rmse_pax": None, "test_rmse_pax": None})
            v5_results.append(res_hgb_v5b)
            print(f"      [HGB-Bal       | {n_v5_features}f] {res_hgb_v5b['fit_sec']:5.1f}s | Val F1={res_hgb_v5b['val_macro_f1']:.4f} | Test F1={res_hgb_v5b['test_macro_f1']:.4f} | Med F1={res_hgb_v5b['per_class_f1_test']['Medium']:.4f} | Ext={res_hgb_v5b['extreme_error_pct_test']:.1f}%")

            # 4) HGBR-Ordinal v5 (log1p squared_error)
            res_ov5_sq, _ = train_eval_hgbr_ordinal(
                "HGBR-Ordinal v5 (log1p sq)", f"v5_{n_v5_features}f", "models/v5/hgbr_ordinal_v5_sq.pkl",
                X_tr_v5_sc, y_tr_pax, y_tr_raw, X_va_v5_sc, y_va_pax, y_va, X_te_v5_sc, y_te_pax, y_te,
                tertile_raw=tertile_raw, class_names=class_names,
                loss="squared_error", use_log1p=True, n_splits=args.oof_folds, max_iter=hgbr_max_iter, seed=SEED,
            )
            v5_results.append(res_ov5_sq)
            print(f"      [HGBR-Ord-SQ   | {n_v5_features}f] {res_ov5_sq['fit_sec']:5.1f}s | Val F1={res_ov5_sq['val_macro_f1']:.4f} | Test F1={res_ov5_sq['test_macro_f1']:.4f} | Med F1={res_ov5_sq['per_class_f1_test']['Medium']:.4f} | Ext={res_ov5_sq['extreme_error_pct_test']:.1f}%")

            # 5) HGBR-Ordinal v5 (poisson)
            res_ov5_poi, _ = train_eval_hgbr_ordinal(
                "HGBR-Ordinal v5 (poisson)", f"v5_{n_v5_features}f", "models/v5/hgbr_ordinal_v5_poisson.pkl",
                X_tr_v5_sc, y_tr_pax, y_tr_raw, X_va_v5_sc, y_va_pax, y_va, X_te_v5_sc, y_te_pax, y_te,
                tertile_raw=tertile_raw, class_names=class_names,
                loss="poisson", use_log1p=False, n_splits=args.oof_folds, max_iter=hgbr_max_iter, seed=SEED,
            )
            v5_results.append(res_ov5_poi)
            print(f"      [HGBR-Ord-POI  | {n_v5_features}f] {res_ov5_poi['fit_sec']:5.1f}s | Val F1={res_ov5_poi['val_macro_f1']:.4f} | Test F1={res_ov5_poi['test_macro_f1']:.4f} | Med F1={res_ov5_poi['per_class_f1_test']['Medium']:.4f} | Ext={res_ov5_poi['extreme_error_pct_test']:.1f}%")

            # 6) HGBR-Ordinal v5 (log1p absolute_error / L1)
            res_ov5_abs, _ = train_eval_hgbr_ordinal(
                "HGBR-Ordinal v5 (log1p L1)", f"v5_{n_v5_features}f", "models/v5/hgbr_ordinal_v5_abs.pkl",
                X_tr_v5_sc, y_tr_pax, y_tr_raw, X_va_v5_sc, y_va_pax, y_va, X_te_v5_sc, y_te_pax, y_te,
                tertile_raw=tertile_raw, class_names=class_names,
                loss="absolute_error", use_log1p=True, n_splits=args.oof_folds, max_iter=hgbr_max_iter, seed=SEED,
            )
            v5_results.append(res_ov5_abs)
            print(f"      [HGBR-Ord-L1   | {n_v5_features}f] {res_ov5_abs['fit_sec']:5.1f}s | Val F1={res_ov5_abs['val_macro_f1']:.4f} | Test F1={res_ov5_abs['test_macro_f1']:.4f} | Med F1={res_ov5_abs['per_class_f1_test']['Medium']:.4f} | Ext={res_ov5_abs['extreme_error_pct_test']:.1f}%")

            # 7) FNN-Ordinal v5 (cumulative BCE)
            res_fnno_v5 = train_eval_fnn_ordinal(
                "FNN-Ordinal v5 (BCE)", f"v5_{n_v5_features}f", "models/v5/fnn_ordinal_v5.keras",
                X_tr_v5_sc, y_tr_raw, X_va_v5_sc, y_va, X_te_v5_sc, y_te, class_names,
                epochs=args.epochs, batch_size=args.batch_size, use_tl=False, seed=SEED,
            )
            v5_results.append(res_fnno_v5)
            print(f"      [FNN-Ord       | {n_v5_features}f] {res_fnno_v5['fit_sec']:5.1f}s | Val F1={res_fnno_v5['val_macro_f1']:.4f} | Test F1={res_fnno_v5['test_macro_f1']:.4f} | Med F1={res_fnno_v5['per_class_f1_test']['Medium']:.4f} | Ext={res_fnno_v5['extreme_error_pct_test']:.1f}%")

            # 8) FNN-TL-Ordinal v5 (Denoising AE + cumulative BCE)
            res_tlo_v5 = train_eval_fnn_ordinal(
                "FNN-TL-Ordinal v5 (AE+BCE)", f"v5_{n_v5_features}f", "models/v5/fnn_tl_ordinal_v5.keras",
                X_tr_v5_sc, y_tr_raw, X_va_v5_sc, y_va, X_te_v5_sc, y_te, class_names,
                epochs=args.epochs, batch_size=args.batch_size, use_tl=True,
                ae_epochs=args.ae_epochs, warmup_epochs=args.warmup_epochs,
                encoder_file="models/v5/encoder_v5.keras", seed=SEED,
            )
            v5_results.append(res_tlo_v5)
            print(f"      [FNN-TL-Ord    | {n_v5_features}f] {res_tlo_v5['fit_sec']:5.1f}s | Val F1={res_tlo_v5['val_macro_f1']:.4f} | Test F1={res_tlo_v5['test_macro_f1']:.4f} | Med F1={res_tlo_v5['per_class_f1_test']['Medium']:.4f} | Ext={res_tlo_v5['extreme_error_pct_test']:.1f}%")

            v5_sorted = sorted(v5_results, key=lambda r: (r["val_macro_f1"], r["val_acc"]), reverse=True)
            best_v5_row = v5_sorted[0]
            v5_best_info = {
                "selection_criterion": "Validation Macro F1-Score tertinggi (tie-breaker: Validation Accuracy tertinggi)",
                "best_model": best_v5_row["model"],
                "feature_set": best_v5_row["feature_set"],
                "n_features": best_v5_row["n_features"],
                "model_type": best_v5_row["model_type"],
                "model_file": best_v5_row["model_file"],
                "val_acc": best_v5_row["val_acc"],
                "val_macro_f1": best_v5_row["val_macro_f1"],
                "test_acc": best_v5_row["test_acc"],
                "test_macro_f1": best_v5_row["test_macro_f1"],
                "medium_precision_test": best_v5_row["per_class_precision_test"]["Medium"],
                "medium_recall_test": best_v5_row["per_class_recall_test"]["Medium"],
                "medium_f1_test": best_v5_row["per_class_f1_test"]["Medium"],
                "extreme_error_pct_test": best_v5_row["extreme_error_pct_test"],
                "within_1_class_pct_test": best_v5_row["within_1_class_pct_test"],
                "delta_vs_best_71f_macro_f1": round(best_v5_row["test_macro_f1"] - best_71_entry["test_macro_f1"], 4),
                "delta_vs_best_71f_medium_f1": round(
                    best_v5_row["per_class_f1_test"]["Medium"] - best_71_entry["per_class_f1_test"]["Medium"], 4
                ),
                "delta_vs_v4_hgb_sj_macro_f1": round(best_v5_row["test_macro_f1"] - 0.4884, 4),
                "ordinal_cutoffs": best_v5_row.get("ordinal_cutoffs"),
                "macro_f1_multipliers": best_v5_row.get("macro_f1_multipliers"),
            }
            v5_meta = {
                "schema_version": 5,
                "base_71_features": FEATURES,
                "dynamic_profile_cols": V5_DYNAMIC_COLS,
                "features_v5": FEATURES_V5,
                "n_features_v5": n_v5_features,
                "smooth_m": float(args.smooth_m),
                "oof_folds": int(args.oof_folds),
                "scaler_file": "models/v5/scaler_v5.pkl",
                "route_profiles_base15": route_profiles_dict,
                "global_fallback_base15": global_fallback_dict,
                "route_quantiles": dyn_tables_dict["route_quantiles"],
                "rt_profiles": dyn_tables_dict["rt_profiles"],
                "rw_profiles": dyn_tables_dict["rw_profiles"],
                "global_fallback_dynamic14": dyn_tables_dict["global_fallback"],
                "thresholds": thresholds_global,
                "thresholds_per_line": thresholds_per_line if args.target_mode == "per_line" else {},
                "target_mode": args.target_mode,
                "granularity": args.granularity,
                "class_names": class_names,
                "models_evaluated": [
                    {
                        "model": r["model"],
                        "feature_set": r["feature_set"],
                        "model_file": r["model_file"],
                        "model_type": r["model_type"],
                        "ordinal_cutoffs": r.get("ordinal_cutoffs"),
                        "macro_f1_multipliers": r.get("macro_f1_multipliers"),
                    }
                    for r in v5_results
                ],
            }
            with open("models/v5/meta_v5.json", "w", encoding="utf-8") as f:
                json.dump(v5_meta, f, indent=2)
            with open("models/v5/v5_results.json", "w", encoding="utf-8") as f:
                json.dump(v5_results, f, indent=2)
            with open("models/v5/v5_best_model_info.json", "w", encoding="utf-8") as f:
                json.dump(v5_best_info, f, indent=2)

        # Metadata app.py (EXACT 71 fitur + kunci calibration agar toggle app.py aktif!)
        meta = {
            "schema_version": 4,
            "model_level": "route_block",
            "granularity": args.granularity,
            "block_hours": int(block_hours),
            "n_blocks": int(n_blocks),
            "block_labels": block_labels,
            "target_mode": args.target_mode,
            "transfer_learning": "Denoising Autoencoder Pretraining -> Frozen Warm-Up -> End-to-End Fine-Tuning (Keras)",
            "source_columns_used": [c for c in raw_cols_list if c != "Booking_ID"] + ["Booking_ID (agregasi Total_Bookings)"],
            "profile_columns": PROFILE_COLS,
            "route_profiles": route_profiles_dict,
            "global_profile_fallback": global_fallback_dict,
            "features": FEATURES,
            "continuous_indices": CONT_IDX,
            "calibration": calibration_by_file,
            "class_names": class_names,
            "cities": cities,
            "railway_lines": lines,
            "from_stations": from_stations,
            "to_stations": to_stations,
            "station_catalog": station_catalog,
            "thresholds": thresholds_global,
            "thresholds_per_line": thresholds_per_line if args.target_mode == "per_line" else {},
            "raw_rows": int(len(df)),
            "raw_cols": int(len(raw_cols_list)),
            "agg_rows": int(len(agg)),
            "agg_cols": int(len(agg_export_cols)),
            "n_routes": int(len(route_stats)),
            "zero_slot_pct": round(zero_pct, 2),
            "split_sizes": {
                "train_raw": int(len(y_tr_raw)),
                "train_smote": int(len(y_tr_smote)),
                "train_smote_jitter": int(len(y_tr_sj)),
                "val": int(len(y_va)),
                "test": int(len(y_te)),
            },
            "raw_train_class_counts": {class_names[int(k)]: int(v) for k, v in zip(*np.unique(y_tr_raw, return_counts=True))},
            "smote_train_class_counts": {class_names[int(k)]: int(v) for k, v in zip(*np.unique(y_tr_smote, return_counts=True))},
            "val_class_counts": {class_names[int(k)]: int(v) for k, v in zip(*np.unique(y_va, return_counts=True))},
            "test_class_counts": {class_names[int(k)]: int(v) for k, v in zip(*np.unique(y_te, return_counts=True))},
            "raw_summary": {
                "total_passengers": int(df["Passengers"].sum()),
                "total_revenue": int(df["Total_Fare"].sum()),
                "unique_dates": int(df["Date_dt"].nunique()),
                "unique_stations": int(len(set(from_stations) | set(to_stations))),
                "unique_routes": int(len(route_stats)),
                "avg_pax_per_slot": round(float(agg["Total_Passengers"].mean()), 2),
                "std_pax_per_slot": round(float(agg["Total_Passengers"].std()), 2),
                "min_pax_per_slot": int(agg["Total_Passengers"].min()),
                "max_pax_per_slot": int(agg["Total_Passengers"].max()),
                "avg_pax_per_hour_line": round(float(df["Passengers"].sum() / (max(1, df["Date_dt"].nunique()) * 24 * max(1, len(lines)))), 2),
            },
            "v5_enabled": not args.skip_v5,
            "v5_artifacts_dir": "models/v5" if not args.skip_v5 else None,
            "v5_feature_count": int(n_v5_features) if not args.skip_v5 else None,
        }
        best_info = {
            "selection_criterion": "Validation Macro F1-Score tertinggi (Kalibrasi OOF Train-Only, tie-breaker: Validation Log Loss terendah)",
            "best_model": best_model_name,
            "best_aug_key": str(best_row["aug_key"]),
            "best_augmentation": str(best_row["augmentation"]),
            "best_model_file": best_model_file,
            "macro_f1_multipliers": best_row["macro_f1_multipliers"],
            "val_acc": float(best_row["val_acc"]),
            "val_macro_f1": float(best_row["val_macro_f1"]),
            "val_logloss": float(best_row["val_logloss"]),
            "raw_val_acc": float(best_row["raw_val_acc"]),
            "raw_val_macro_f1": float(best_row["raw_val_macro_f1"]),
            "test_acc": float(best_row["test_acc"]),
            "test_macro_f1": float(best_row["test_macro_f1"]),
            "test_logloss": float(best_row["test_logloss"]),
            "raw_test_acc": float(best_row["raw_test_acc"]),
            "raw_test_macro_f1": float(best_row["raw_test_macro_f1"]),
            "overfit_gap_pct": float(best_row["overfit_gap_pct"]),
            "test_standard_error_pct": round(se_acc * 100, 2),
            "test_95ci_random_pct": [round((1 / 3 - 1.96 * se_acc) * 100, 2), round((1 / 3 + 1.96 * se_acc) * 100, 2)],
            "best_per_model_aug": best_per_model,
            "active_model_files": file_map,
            "per_model_multipliers": mult_map,
            "v3_baseline_val_macro_f1": 0.3419,
        }

        with open("models/meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        with open("models/model_results.json", "w", encoding="utf-8") as f:
            json.dump(strip_for_app_json(df_res.replace({np.nan: None}).to_dict(orient="records")), f, indent=2)
        with open("models/best_model_info.json", "w", encoding="utf-8") as f:
            json.dump(best_info, f, indent=2)
        with open("models/fnn_histories.json", "w", encoding="utf-8") as f:
            json.dump(fnn_histories, f, indent=2)
        with open("models/tl_histories.json", "w", encoding="utf-8") as f:
            json.dump(tl_histories, f, indent=2)

        print("\n[7/7] Menyimpan grafik evaluasi ke assets/ & assets/v5/...")
        save_training_charts(fnn_histories, tl_histories, best_info, df_res, route_stats, agg, class_names, block_hours)
        if v5_results and v5_best_info and best_v5_row is not None:
            save_v5_charts(v5_results, v5_results[0], best_v5_row, class_names)

        print(f"\n{'='*92}")
        print(f"SELESAI dalam {time.time() - t0_all:.1f} detik!")
        print(f"  [app.py 71-fitur -> models/] Model Aktif : {best_info['best_model']} | {best_info['best_augmentation']}")
        print(f"                               Val Macro F1: {best_info['val_macro_f1']:.4f} | Test Macro F1: {best_info['test_macro_f1']:.4f} | Acc: {best_info['test_acc']*100:.2f}% | Gap: {best_info['overfit_gap_pct']:.2f}%")
        if v5_best_info:
            print(f"  [v5 / Ordinal -> models/v5/] Terbaik     : {v5_best_info['best_model']} ({v5_best_info['feature_set']})")
            print(f"                               Val Macro F1: {v5_best_info['val_macro_f1']:.4f} | Test Macro F1: {v5_best_info['test_macro_f1']:.4f} | Acc: {v5_best_info['test_acc']*100:.2f}%")
            print(f"                               Medium Test : Prec={v5_best_info['medium_precision_test']*100:.1f}% | Rec={v5_best_info['medium_recall_test']*100:.1f}% | F1={v5_best_info['medium_f1_test']:.4f}")
            print(f"                               Ekstrem L↔H : {v5_best_info['extreme_error_pct_test']:.2f}% (≤1 kelas: {v5_best_info['within_1_class_pct_test']:.2f}%)")
            print(f"                               Δ vs 71f    : {v5_best_info['delta_vs_best_71f_macro_f1']:+.4f} Macro F1 | {v5_best_info['delta_vs_best_71f_medium_f1']:+.4f} Med F1")
            print(f"\n  Ringkasan Ablasi (urut Validation Macro F1):")
            print(f"  {'Model':28s} | {'Set':9s} | {'ValF1':>6s} | {'TstF1':>6s} | {'Acc%':>6s} | {'MedP':>5s} | {'MedR':>5s} | {'MedF1':>6s} | {'Ext%':>5s} | {'W1%':>5s}")
            print(f"  {'-'*104}")
            for r in sorted(v5_results, key=lambda z: z["val_macro_f1"], reverse=True):
                print(
                    f"  {r['model']:28s} | {r['feature_set']:9s} | {r['val_macro_f1']:6.4f} | "
                    f"{r['test_macro_f1']:6.4f} | {r['test_acc']*100:6.2f} | "
                    f"{r['per_class_precision_test']['Medium']*100:5.1f} | "
                    f"{r['per_class_recall_test']['Medium']*100:5.1f} | "
                    f"{r['per_class_f1_test']['Medium']:6.4f} | "
                    f"{r['extreme_error_pct_test']:5.1f} | {r['within_1_class_pct_test']:5.1f}"
                )
        print(f"{'='*92}")
    finally:
        os.chdir(orig_cwd)


if __name__ == "__main__":
    main()
