"""
RailForecast v4: Unreserved Railway Demand & Traffic Analytics
Pipeline Retraining Level Rute (semua 13 kolom fitur UTS 2025, bebas data leakage)
+ Augmentasi Train-Only (SMOTE & SMOTE + Jitter 2x)
+ Transfer Learning Tabular (Denoising Autoencoder Pretraining -> Freeze Warm-Up -> Fine-Tuning)
+ Kalibrasi Macro F1 (Bayes-optimal class multipliers di-fit HANYA pada Train set).

Bebas data leakage:
  1) Split 64% Train / 16% Val / 20% Test (stratified per Railway_Line) dilakukan PERTAMA.
  2) Threshold tertil (Low/Medium/High), profil historis rute dari 13 kolom, dan StandardScaler
     di-fit HANYA pada Train set (tidak pernah menyentuh Val maupun Test).
  3) Augmentasi SMOTE dan SMOTE + Jitter (2x) dijalankan HANYA pada Train set.
  4) Jitter Gaussian hanya diberikan pada kolom kontinu (siklikal sin/cos + profil historis).
  5) Multiplier kalibrasi Macro F1 di-tune HANYA pada distribusi Train asli (X_tr_sc, y_tr_raw).
  6) Seleksi model terbaik memakai Validation Macro F1 (tie-breaker: Val Log Loss).

Contoh menjalankan:
    python train.py --input Uts_Data.csv
    python train.py --input Uts_Data.csv --target-mode per_line --granularity 6h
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
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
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


def smote_resample(X_tr: np.ndarray, y_tr: np.ndarray, k: int = 5, seed: int = SEED):
    """Gunakan imblearn SMOTE jika tersedia, atau fallback interpolasi kNN identik."""
    counts = np.bincount(y_tr)
    min_count = counts[counts > 0].min()
    k_eff = max(1, min(k, int(min_count) - 1))
    if np.all(counts[counts > 0] == counts.max()):
        return X_tr.astype(np.float32), y_tr.astype(np.int32)
    try:
        from imblearn.over_sampling import SMOTE
        smote = SMOTE(k_neighbors=k_eff, random_state=seed)
        X_res, y_res = smote.fit_resample(X_tr, y_tr)
        return X_res.astype(np.float32), y_res.astype(np.int32)
    except ImportError:
        rng = np.random.default_rng(seed)
        classes, cls_counts = np.unique(y_tr, return_counts=True)
        max_c = cls_counts.max()
        X_list, y_list = [X_tr], [y_tr]
        for cls, cnt in zip(classes, cls_counts):
            n_gen = max_c - cnt
            if n_gen <= 0:
                continue
            X_cls = X_tr[y_tr == cls]
            nn = NearestNeighbors(n_neighbors=k_eff + 1, n_jobs=-1).fit(X_cls)
            _, idx = nn.kneighbors(X_cls)
            idx = idx[:, 1:]
            chosen = rng.integers(0, len(X_cls), size=n_gen)
            neigh = idx[chosen, rng.integers(0, k_eff, size=n_gen)]
            lam = rng.random((n_gen, 1), dtype=np.float32)
            synth = X_cls[chosen] + lam * (X_cls[neigh] - X_cls[chosen])
            X_list.append(synth.astype(np.float32))
            y_list.append(np.full(n_gen, cls, dtype=np.int32))
        return np.vstack(X_list).astype(np.float32), np.concatenate(y_list).astype(np.int32)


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


def build_denoising_autoencoder(input_dim: int, noise_std: float = 0.05, l2_val: float = 1e-4):
    """Encoder bersih (tanpa noise saat inferensi) + Denoising Autoencoder untuk pretraining tanpa label."""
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
    """Bangun FNN Transfer Learning memakai bobot encoder pretrained."""
    cls_inp = layers.Input(shape=(input_dim,), name="tl_input")
    z = encoder(cls_inp)
    h = layers.Dense(32, activation="relu", name="cls_h1")(z)
    h = layers.BatchNormalization(name="cls_bn1")(h)
    h = layers.Dropout(0.25, name="cls_drop1")(h)
    out = layers.Dense(num_classes, activation="softmax", name="cls_out")(h)
    return keras.Model(inputs=cls_inp, outputs=out, name="FNN_TL")


def _fast_macro_f1_3c(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro F1 vektorisasi super cepat untuk 3 kelas."""
    cm = np.bincount(y_true * 3 + y_pred, minlength=9).reshape(3, 3)
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(axis=1) + cm.sum(axis=0)
    f1s = np.where(denom > 0, (2.0 * tp) / denom, 0.0)
    return float(f1s.mean())


def tune_macro_f1_multipliers(probs_tr_raw: np.ndarray, y_tr_raw: np.ndarray) -> tuple[list[float], float]:
    """
    Bayes-optimal Macro F1 class multipliers [1.0, a1, a2] di-fit HANYA pada Train set asli
    (X_tr_sc, y_tr_raw), tidak pernah menyentuh Val maupun Test.
    """
    yt = y_tr_raw.astype(np.int32)
    p = probs_tr_raw.astype(np.float32)
    # Coarse grid
    best_f1, best_a = -1.0, (1.0, 1.0, 1.0)
    for a1 in np.linspace(0.75, 2.25, 16):
        for a2 in np.linspace(0.70, 1.60, 10):
            pred = np.argmax(p * np.array([1.0, a1, a2], dtype=np.float32), axis=1).astype(np.int32)
            f1 = _fast_macro_f1_3c(yt, pred)
            if f1 > best_f1:
                best_f1 = f1
                best_a = (1.0, float(a1), float(a2))
    # Fine grid around best
    for a1 in np.linspace(max(0.5, best_a[1] - 0.15), best_a[1] + 0.15, 13):
        for a2 in np.linspace(max(0.5, best_a[2] - 0.12), best_a[2] + 0.12, 13):
            pred = np.argmax(p * np.array([1.0, a1, a2], dtype=np.float32), axis=1).astype(np.int32)
            f1 = _fast_macro_f1_3c(yt, pred)
            if f1 > best_f1:
                best_f1 = f1
                best_a = (1.0, float(a1), float(a2))
    return [round(v, 4) for v in best_a], round(float(best_f1), 4)


def eval_probs(
    model_name, aug_key, aug_label, n_train, fit_sec,
    probs_tr_fit, y_tr_fit, probs_tr_raw, y_tr_raw,
    probs_va, y_va, probs_te, y_te, class_names,
):
    # Raw (uncalibrated argmax) metrics
    ptr_raw_arg = np.argmax(probs_tr_fit, axis=1)
    pva_raw = np.argmax(probs_va, axis=1)
    pte_raw = np.argmax(probs_te, axis=1)
    raw_val_f1 = float(f1_score(y_va, pva_raw, average="macro", zero_division=0))
    raw_te_f1 = float(f1_score(y_te, pte_raw, average="macro", zero_division=0))
    raw_val_acc = float(accuracy_score(y_va, pva_raw))
    raw_te_acc = float(accuracy_score(y_te, pte_raw))

    # Train-only Macro F1 calibration (never touches val or test!)
    mult, tr_raw_cal_f1 = tune_macro_f1_multipliers(probs_tr_raw, y_tr_raw)
    m_arr = np.array(mult, dtype=np.float32)

    ptr_cal_raw = np.argmax(probs_tr_raw * m_arr, axis=1)
    pva_cal = np.argmax(probs_va * m_arr, axis=1)
    pte_cal = np.argmax(probs_te * m_arr, axis=1)

    cal_val_f1 = float(f1_score(y_va, pva_cal, average="macro", zero_division=0))
    cal_te_f1 = float(f1_score(y_te, pte_cal, average="macro", zero_division=0))
    cal_val_acc = float(accuracy_score(y_va, pva_cal))
    cal_te_acc = float(accuracy_score(y_te, pte_cal))

    # Primary metrics = calibrated (since Macro F1 decision rule is fit strictly on train)
    # Also retain raw_* fields for full transparency!
    return {
        "model": model_name,
        "aug_key": aug_key,
        "augmentation": aug_label,
        "n_train": int(n_train),
        "fit_sec": round(float(fit_sec), 2),
        "train_acc": round(float(accuracy_score(y_tr_raw, ptr_cal_raw)), 4),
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
        "confusion_matrix_test": confusion_matrix(y_te, pte_cal, labels=[0, 1, 2]).tolist(),
        "confusion_matrix_test_raw": confusion_matrix(y_te, pte_raw, labels=[0, 1, 2]).tolist(),
    }


def compute_train_route_profiles(df_raw: pd.DataFrame, agg_df: pd.DataFrame, train_idx: np.ndarray):
    """
    Hitung profil historis rute dari SELURUH kolom transaksi UTS 2025
    (Ticket_Type, Booking_Mode, Payment_Type, Passengers, Total_Fare)
    HANYA dari slot yang masuk Train set (BEBAS data leakage).
    """
    tr_agg = agg_df.loc[train_idx].copy()
    slot_keys = tr_agg[["Date_dt", "Time_Block", "Railway_Line", "From_Station", "To_Station"]].drop_duplicates()

    # Exact slot-level passenger/booking/revenue stats across ALL train slots (incl. 0-booking slots)
    slot_stats = tr_agg.groupby(["Railway_Line", "From_Station", "To_Station"], as_index=False).agg(
        Hist_Avg_Pax=("Total_Passengers", "mean"),
        Hist_Std_Pax=("Total_Passengers", "std"),
        Hist_Avg_Bookings=("Total_Bookings", "mean"),
        Hist_Avg_Revenue=("Total_Revenue", "mean"),
    )
    slot_stats["Hist_Std_Pax"] = slot_stats["Hist_Std_Pax"].fillna(0.0)

    # Exact transaction-level ticket/mode/payment/fare/group-size stats strictly from Train slots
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

    # Global Train-only fallback values for any unseen route at inference time
    global_fallback = {
        "Hist_Avg_Pax": float(tr_agg["Total_Passengers"].mean()),
        "Hist_Std_Pax": float(tr_agg["Total_Passengers"].std()),
        "Hist_Avg_Bookings": float(tr_agg["Total_Bookings"].mean()),
        "Hist_Avg_Revenue": float(tr_agg["Total_Revenue"].mean()),
        "Hist_Avg_Fare_Per_Pax": float(tr_tx["Fare_Per_Pax"].mean()),
        "Hist_Avg_Group_Size": float(tr_tx["Passengers"].mean()),
        "Hist_Pct_Single": float(tr_tx["is_Single"].mean()),
        "Hist_Pct_Return": float(tr_tx["is_Return"].mean()),
        "Hist_Pct_Monthly": float(tr_tx["is_Monthly"].mean()),
        "Hist_Pct_Paperless": float(tr_tx["is_Paperless"].mean()),
        "Hist_Pct_UPI": float(tr_tx["is_UPI"].mean()),
        "Hist_Pct_Cash": float(tr_tx["is_Cash"].mean()),
        "Hist_Pct_Wallet": float(tr_tx["is_Wallet"].mean()),
        "Hist_Pct_Credit": float(tr_tx["is_Credit"].mean()),
        "Hist_Pct_Debit": float(tr_tx["is_Debit"].mean()),
    }
    for c in PROFILE_COLS:
        prof_df[c] = prof_df[c].fillna(global_fallback[c]).astype(np.float32)

    # Serializable dict for meta.json (used identically by app.py during inference)
    route_profiles = {}
    for _, row in prof_df.iterrows():
        key = f"{row['Railway_Line']}||{row['From_Station']}||{row['To_Station']}"
        route_profiles[key] = {c: round(float(row[c]), 6) for c in PROFILE_COLS}

    global_fallback_rounded = {c: round(float(v), 6) for c, v in global_fallback.items()}
    return prof_df, route_profiles, global_fallback_rounded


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
    """Konstruksi matriks fitur 71 kolom identik dengan app.py (semua 13 kolom UTS 2025, zero leakage)."""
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

    # Merge train-only historical profiles for ALL 13 columns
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


def save_training_charts(fnn_histories, tl_histories, best_info, df_res, route_stats_df, agg_df, class_names, block_hours):
    """Simpan seluruh visualisasi evaluasi ke assets/."""
    # 1. Kurva FNN (Scratch)
    fnn_aug_key = best_info["best_per_model_aug"]["FNN (Keras)"]
    h = fnn_histories.get(fnn_aug_key, fnn_histories.get("SMOTE_Jitter"))
    if h:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=150)
        fig.patch.set_facecolor("#FFFFFF")
        ep = range(1, len(h["loss"]) + 1)
        axes[0].plot(ep, h["loss"], label="Train Loss", color=TOQ_RED, linewidth=2.2, marker="o", markersize=4)
        axes[0].plot(ep, h["val_loss"], label="Val Loss", color=TOQ_BLUE, linewidth=2.2, marker="s", markersize=4)
        axes[0].set_title(f"FNN Scratch Loss ({fnn_aug_key})", fontweight="bold", color=TOQ_DARK)
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Sparse Categorical Crossentropy")
        axes[0].legend()
        axes[0].grid(True, linestyle="--", alpha=0.4)

        axes[1].plot(ep, h["accuracy"], label="Train Acc", color=TOQ_RED, linewidth=2.2, marker="o", markersize=4)
        axes[1].plot(ep, h["val_accuracy"], label="Val Acc", color=TOQ_GREEN, linewidth=2.2, marker="s", markersize=4)
        axes[1].axhline(1 / 3, linestyle="--", color=TOQ_DARK, linewidth=1.2, label="Acak (33,3%)")
        axes[1].set_title(f"FNN Scratch Accuracy ({fnn_aug_key})", fontweight="bold", color=TOQ_DARK)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].legend()
        axes[1].grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig("assets/fnn_training_curves.png", dpi=150)
        plt.close()

    # 2. Kurva Transfer Learning (Denoising AE -> Frozen Warm-Up -> Unfreeze Fine-Tune)
    tl_aug_key = best_info["best_per_model_aug"]["FNN-TL (Transfer Learning)"]
    th = tl_histories.get(tl_aug_key, tl_histories.get("SMOTE_Jitter"))
    if th:
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), dpi=150)
        fig.patch.set_facecolor("#FFFFFF")

        ep_ae = range(1, len(th["ae_loss"]) + 1)
        axes[0].plot(ep_ae, th["ae_loss"], label="Train MSE", color=TOQ_VIOLET, linewidth=2.2, marker="o", markersize=4)
        axes[0].plot(ep_ae, th["ae_val_loss"], label="Val MSE", color=TOQ_ORANGE, linewidth=2.2, marker="s", markersize=4)
        axes[0].set_title(f"Tahap 1: Pretraining AE ({tl_aug_key})", fontweight="bold", fontsize=10, color=TOQ_DARK)
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Reconstruction MSE")
        axes[0].legend()
        axes[0].grid(True, linestyle="--", alpha=0.4)

        ep_cls = range(1, len(th["loss"]) + 1)
        unfreeze_ep = th["unfreeze_epoch"]
        axes[1].plot(ep_cls, th["loss"], label="Train Loss", color=TOQ_RED, linewidth=2.2, marker="o", markersize=3.5)
        axes[1].plot(ep_cls, th["val_loss"], label="Val Loss", color=TOQ_BLUE, linewidth=2.2, marker="s", markersize=3.5)
        axes[1].axvline(unfreeze_ep + 0.5, linestyle="--", color=TOQ_VIOLET, linewidth=1.6, label="Unfreeze Encoder")
        axes[1].set_title("Tahap 2: Freeze → Fine-Tune Loss", fontweight="bold", fontsize=10, color=TOQ_DARK)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Sparse Categorical Crossentropy")
        axes[1].legend(fontsize=8)
        axes[1].grid(True, linestyle="--", alpha=0.4)

        axes[2].plot(ep_cls, th["accuracy"], label="Train Acc", color=TOQ_RED, linewidth=2.2, marker="o", markersize=3.5)
        axes[2].plot(ep_cls, th["val_accuracy"], label="Val Acc", color=TOQ_GREEN, linewidth=2.2, marker="s", markersize=3.5)
        axes[2].axvline(unfreeze_ep + 0.5, linestyle="--", color=TOQ_VIOLET, linewidth=1.6, label="Unfreeze Encoder")
        axes[2].axhline(1 / 3, linestyle=":", color=TOQ_DARK, linewidth=1.2, label="Acak (33,3%)")
        axes[2].set_title("Tahap 2: Freeze → Fine-Tune Accuracy", fontweight="bold", fontsize=10, color=TOQ_DARK)
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("Accuracy")
        axes[2].legend(fontsize=8)
        axes[2].grid(True, linestyle="--", alpha=0.4)

        plt.tight_layout()
        plt.savefig("assets/tl_training_curves.png", dpi=150)
        plt.close()

    # 3. Confusion Matrix: Raw Argmax vs Calibrated Macro F1 (Model Terpilih)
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
            f"Kalibrasi Macro F1 (Train-Only): {best_model_name}\nTest Acc={best_row['test_acc']*100:.2f}% | Macro F1={best_row['test_macro_f1']:.4f}",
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
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
    plt.tight_layout()
    plt.savefig("assets/best_model_cm.png", dpi=150)
    plt.close()

    # 4. Perbandingan 4 Model x 3 Augmentasi (Test Macro F1 Calibrated)
    fig, ax = plt.subplots(figsize=(12.2, 4.8), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    models_order = ["Random Forest", "HistGradientBoosting", "FNN (Keras)", "FNN-TL (Transfer Learning)"]
    aug_order = [("Baseline", "Baseline (Tanpa Aug)", TOQ_SLATE), ("SMOTE", "SMOTE (Balancing)", TOQ_BLUE), ("SMOTE_Jitter", "SMOTE + Jitter (2x)", TOQ_RED)]
    x = np.arange(len(models_order))
    w = 0.25
    for idx, (ak, al, col) in enumerate(aug_order):
        vals = []
        for m in models_order:
            sub = df_res[(df_res["model"] == m) & (df_res["aug_key"] == ak)]
            vals.append(float(sub.iloc[0]["test_macro_f1"]) if not sub.empty else 0.0)
        bars = ax.bar(x + (idx - 1) * w, vals, width=w, label=al, color=col, edgecolor=TOQ_DARK, linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.axhline(1 / 3, linestyle="--", color=TOQ_DARK, linewidth=1.3, label="Tebak Acak (0,333)")
    ax.axhline(0.3419, linestyle=":", color=TOQ_ORANGE, linewidth=1.5, label="v3 per_line Lama (0,342)")
    ax.set_xticks(x)
    ax.set_xticklabels(models_order, fontweight="bold", fontsize=9.5)
    ax.set_ylim(0, min(1.0, max(df_res["test_macro_f1"].max() + 0.1, 0.58)))
    ax.set_ylabel("Test Macro F1-Score (Kalibrasi Train-Only)")
    ax.set_title("Perbandingan 12 Model (4 Arsitektur × 3 Augmentasi) — Test Macro F1", fontweight="bold", color=TOQ_DARK)
    ax.legend(ncol=3, fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("assets/model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 5. Share Jalur vs Rata-rata Penumpang per Rute + Zero % Aktual
    line_order = [l for l in ["Central", "Harbour", "Western", "Pune"] if l in route_stats_df["Railway_Line"].unique()]
    ls = route_stats_df.groupby("Railway_Line").agg(
        n_routes=("From_Station", "count"),
        total_pax=("passengers", "sum"),
        avg_pax_route=("passengers", "mean"),
    ).reindex(line_order)
    zero_actual = (agg_df.assign(is_zero=(agg_df["Total_Bookings"] == 0).astype(float))
                   .groupby("Railway_Line")["is_zero"].mean().reindex(line_order) * 100)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    colors = [LINE_COLORS.get(l, TOQ_BLUE) for l in line_order]

    axes[0].bar(line_order, ls["total_pax"] / 1000, color=colors, edgecolor=TOQ_DARK, linewidth=0.7)
    axes[0].set_title("Total Pax Tahunan per Jalur (ribu)", fontweight="bold", fontsize=10, color=TOQ_DARK)
    for i, (val, nr) in enumerate(zip(ls["total_pax"], ls["n_routes"])):
        axes[0].text(i, val / 1000 + 8, f"{val/1000:.1f}k\n({nr} rute)", ha="center", fontsize=8, fontweight="bold")
    axes[0].set_ylim(0, max(ls["total_pax"] / 1000) * 1.25)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].bar(line_order, ls["avg_pax_route"] / 1000, color=colors, edgecolor=TOQ_DARK, linewidth=0.7)
    axes[1].set_title("Rata-rata Pax / Rute / Tahun (ribu)", fontweight="bold", fontsize=10, color=TOQ_DARK)
    for i, val in enumerate(ls["avg_pax_route"]):
        axes[1].text(i, val / 1000 + 0.7, f"{val/1000:.1f}k", ha="center", fontsize=8, fontweight="bold")
    axes[1].set_ylim(0, max(ls["avg_pax_route"] / 1000) * 1.22)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    axes[2].bar(line_order, zero_actual, color=colors, edgecolor=TOQ_DARK, linewidth=0.7)
    axes[2].set_title(f"Slot Kosong Aktual ({block_hours}h Block, %)", fontweight="bold", fontsize=10, color=TOQ_DARK)
    for i, val in enumerate(zero_actual):
        axes[2].text(i, val + max(0.3, zero_actual.max() * 0.03), f"{val:.2f}%", ha="center", fontsize=8, fontweight="bold")
    axes[2].set_ylim(0, max(5.0, zero_actual.max() * 1.3))
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig("assets/route_sparsity_and_share.png", dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Retrain RailForecast v4 (all 13 cols + TL + Macro F1 calibration)")
    parser.add_argument("--input", type=str, default="Uts_Data.csv", help="Path ke Uts_Data.csv")
    parser.add_argument("--granularity", choices=["6h", "4h", "1h", "day"], default="6h")
    parser.add_argument("--target-mode", choices=["global", "per_line"], default="global",
                        help="global: tertil gabungan (menangkap kepadatan struktural rute); per_line: tertil per jalur")
    parser.add_argument("--epochs", type=int, default=16, help="Maks epoch FNN Scratch & TL Fine-Tuning")
    parser.add_argument("--ae-epochs", type=int, default=8, help="Epoch pretraining Denoising Autoencoder")
    parser.add_argument("--warmup-epochs", type=int, default=5, help="Epoch frozen warm-up FNN-TL")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--output-dir", type=str, default=".")
    args = parser.parse_args()

    block_hours = GRANULARITY_HOURS[args.granularity]
    n_blocks = 24 // block_hours
    block_labels = format_block_labels(block_hours)

    for sub in ["models", "data", "assets"]:
        os.makedirs(os.path.join(args.output_dir, sub), exist_ok=True)
    input_abs = os.path.abspath(args.input)
    orig_cwd = os.getcwd()
    os.chdir(args.output_dir)

    try:
        t0_all = time.time()
        print(f"[1/6] Membaca dataset (semua 13 kolom fitur + Booking_ID): {args.input}")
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

        # Indikator biner untuk seluruh kolom transaksi (Ticket_Type, Booking_Mode, Payment_Type)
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

        # Simpan ringkasan EDA untuk Tab 4 Streamlit (mencakup semua 13 kolom!)
        print("[2/6] Menyimpan tabel EDA lengkap (13 kolom) ke data/...")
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

        # Full Cartesian Grid (Date x Time_Block x Valid Route)
        print(f"[3/6] Membangun Full Grid (Date x {args.granularity} block x {len(route_stats)} rute)...")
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

        agg = grid.merge(obs, on=["Date_dt", "Time_Block", "City", "Railway_Line", "From_Station", "To_Station"], how="left")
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

        # Tertil HANYA pada Train set
        class_names = ["Low", "Medium", "High"]
        g_t1, g_t2 = agg.loc[train_idx, "Total_Passengers"].quantile([1 / 3, 2 / 3]).values
        thresholds_global = {"low_max": int(round(g_t1)), "medium_max": int(round(g_t2))}
        thresholds_per_line = {}

        if args.target_mode == "per_line":
            y_all = np.zeros(len(agg), dtype=np.int32)
            for ln in lines:
                tr_mask_ln = agg.index.isin(train_idx) & (agg["Railway_Line"] == ln)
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

        agg["Demand_Label"] = agg["Demand_Class"].map({0: "Low", 1: "Medium", 2: "High"})
        agg_export_cols = [
            "Date", "MonthNum", "DayOfMonth", "DayOfWeek", "DayOfYear", "Week",
            "Time_Block", "Railway_Line", "City", "From_Station", "To_Station",
            "Total_Passengers", "Total_Bookings", "Total_Revenue",
            "Demand_Class", "Demand_Label",
        ]
        agg[agg_export_cols].to_csv("data/agg_demand.csv", index=False)

        # Profil historis rute 13 kolom — HANYA dihitung dari Train set (BEBAS leakage!)
        print("      Menghitung profil historis rute dari seluruh 13 kolom (train-only)...")
        prof_df, route_profiles_dict, global_fallback_dict = compute_train_route_profiles(df, agg, train_idx.values)

        # Bangun matriks fitur 71 kolom
        X_all, FEATURES, CONT_IDX = build_feature_matrix(
            agg, prof_df, global_fallback_dict, lines, from_stations, to_stations, n_blocks, block_hours
        )
        y_all = agg["Demand_Class"].values.astype(np.int32)

        X_tr_raw, y_tr_raw = X_all[train_idx], y_all[train_idx]
        X_va_raw, y_va = X_all[val_idx], y_all[val_idx]
        X_te_raw, y_te = X_all[test_idx], y_all[test_idx]

        # StandardScaler fit HANYA pada Train set
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr_raw).astype(np.float32)
        X_va_sc = scaler.transform(X_va_raw).astype(np.float32)
        X_te_sc = scaler.transform(X_te_raw).astype(np.float32)
        joblib.dump(scaler, "models/scaler.pkl")

        print(f"[4/6] Augmentasi train-only (SMOTE & SMOTE + Jitter 2x) | n_fitur={len(FEATURES)} | cont_jitter={len(CONT_IDX)}...")
        t_aug = time.time()
        X_tr_smote, y_tr_smote = smote_resample(X_tr_sc, y_tr_raw, k=5, seed=SEED)
        rng = np.random.default_rng(SEED)
        X_jit = X_tr_smote.copy()
        X_jit[:, CONT_IDX] += rng.normal(0, 0.05, size=(len(X_jit), len(CONT_IDX))).astype(np.float32)
        X_tr_sj = np.vstack([X_tr_smote, X_jit]).astype(np.float32)
        y_tr_sj = np.concatenate([y_tr_smote, y_tr_smote]).astype(np.int32)
        print(f"      Selesai ({time.time()-t_aug:.1f}s) -> Raw: {len(y_tr_raw):,} | SMOTE: {len(y_tr_smote):,} | SMOTE+Jitter: {len(y_tr_sj):,}")

        train_sets = [
            ("Baseline", "Baseline (Tanpa Aug)", X_tr_sc, y_tr_raw),
            ("SMOTE", "SMOTE (Balancing)", X_tr_smote, y_tr_smote),
            ("SMOTE_Jitter", "SMOTE + Jitter (2x)", X_tr_sj, y_tr_sj),
        ]

        print("[5/6] Melatih 4 arsitektur model di 3 skenario data train (12 model, termasuk Transfer Learning)...")
        results = []
        fnn_histories = {}
        tl_histories = {}
        for aug_key, aug_label, X_tr, y_tr in train_sets:
            # 1. Random Forest
            ts = time.time()
            rf = RandomForestClassifier(
                n_estimators=150, max_depth=10, min_samples_leaf=25,
                random_state=SEED, n_jobs=-1
            )
            rf.fit(X_tr, y_tr)
            rf_sec = time.time() - ts
            joblib.dump(rf, f"models/rf_{aug_key}.pkl")
            res_rf = eval_probs(
                "Random Forest", aug_key, aug_label, len(y_tr), rf_sec,
                rf.predict_proba(X_tr), y_tr,
                rf.predict_proba(X_tr_sc), y_tr_raw,
                rf.predict_proba(X_va_sc), y_va,
                rf.predict_proba(X_te_sc), y_te, class_names,
            )
            results.append(res_rf)
            print(f"      [RF     | {aug_key:12s}] {rf_sec:5.1f}s | Raw F1={res_rf['raw_val_macro_f1']:.4f} | Cal Val F1={res_rf['val_macro_f1']:.4f} | Test F1={res_rf['test_macro_f1']:.4f}")

            # 2. HistGradientBoosting
            ts = time.time()
            hgb = HistGradientBoostingClassifier(
                max_iter=150, learning_rate=0.05, max_depth=6, min_samples_leaf=40,
                l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
                n_iter_no_change=10, random_state=SEED
            )
            hgb.fit(X_tr, y_tr)
            hgb_sec = time.time() - ts
            joblib.dump(hgb, f"models/hgb_{aug_key}.pkl")
            res_hgb = eval_probs(
                "HistGradientBoosting", aug_key, aug_label, len(y_tr), hgb_sec,
                hgb.predict_proba(X_tr), y_tr,
                hgb.predict_proba(X_tr_sc), y_tr_raw,
                hgb.predict_proba(X_va_sc), y_va,
                hgb.predict_proba(X_te_sc), y_te, class_names,
            )
            res_hgb["n_iter_actual"] = int(hgb.n_iter_)
            results.append(res_hgb)
            print(f"      [HGB    | {aug_key:12s}] {hgb_sec:5.1f}s | Raw F1={res_hgb['raw_val_macro_f1']:.4f} | Cal Val F1={res_hgb['val_macro_f1']:.4f} | Test F1={res_hgb['test_macro_f1']:.4f}")

            # 3. FNN (Keras) — From Scratch
            ts = time.time()
            tf.keras.utils.set_random_seed(SEED)
            fnn = build_fnn_scratch(X_tr.shape[1], num_classes=3, lr=1e-3, dropout_rate=0.3, l2_val=1e-3)
            hist = fnn.fit(
                X_tr, y_tr,
                validation_data=(X_va_sc, y_va),
                epochs=args.epochs,
                batch_size=args.batch_size,
                callbacks=[
                    callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
                    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=0),
                ],
                verbose=0,
            )
            fnn_sec = time.time() - ts
            fnn.save(f"models/fnn_{aug_key}.keras")
            fnn_histories[aug_key] = {k: [round(float(v), 5) for v in vals] for k, vals in hist.history.items()}
            res_fnn = eval_probs(
                "FNN (Keras)", aug_key, aug_label, len(y_tr), fnn_sec,
                fnn.predict(X_tr, batch_size=2048, verbose=0), y_tr,
                fnn.predict(X_tr_sc, batch_size=2048, verbose=0), y_tr_raw,
                fnn.predict(X_va_sc, batch_size=2048, verbose=0), y_va,
                fnn.predict(X_te_sc, batch_size=2048, verbose=0), y_te, class_names,
            )
            res_fnn["epochs_run"] = int(len(hist.history["loss"]))
            results.append(res_fnn)
            print(f"      [FNN    | {aug_key:12s}] {fnn_sec:5.1f}s | Raw F1={res_fnn['raw_val_macro_f1']:.4f} | Cal Val F1={res_fnn['val_macro_f1']:.4f} | Test F1={res_fnn['test_macro_f1']:.4f}")

            # 4. FNN-TL (Transfer Learning: Denoising AE Pretrain -> Frozen Warm-Up -> Fine-Tuning)
            ts = time.time()
            tf.keras.utils.set_random_seed(SEED + 100)
            encoder, ae = build_denoising_autoencoder(X_tr.shape[1], noise_std=0.05, l2_val=1e-4)
            ae_hist = ae.fit(
                X_tr, X_tr,
                validation_data=(X_va_sc, X_va_sc),
                epochs=args.ae_epochs,
                batch_size=args.batch_size,
                callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)],
                verbose=0,
            )
            encoder.save(f"models/encoder_{aug_key}.keras")

            # Stage 2A: Transfer weights + Freeze Encoder warm-up
            fnn_tl = build_fnn_tl_from_encoder(encoder, X_tr.shape[1], num_classes=3)
            encoder.trainable = False
            fnn_tl.compile(
                optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )
            h_warm = fnn_tl.fit(
                X_tr, y_tr,
                validation_data=(X_va_sc, y_va),
                epochs=args.warmup_epochs,
                batch_size=args.batch_size,
                callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)],
                verbose=0,
            )
            unfreeze_ep = len(h_warm.history["loss"])

            # Stage 2B: Unfreeze Encoder + End-to-End Fine-Tuning
            encoder.trainable = True
            fnn_tl.compile(
                optimizer=keras.optimizers.Adam(learning_rate=2e-4),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )
            h_fine = fnn_tl.fit(
                X_tr, y_tr,
                validation_data=(X_va_sc, y_va),
                epochs=args.epochs,
                batch_size=args.batch_size,
                callbacks=[
                    callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
                    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=0),
                ],
                verbose=0,
            )
            tl_sec = time.time() - ts
            fnn_tl.save(f"models/fnn_tl_{aug_key}.keras")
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
                fnn_tl.predict(X_tr, batch_size=2048, verbose=0), y_tr,
                fnn_tl.predict(X_tr_sc, batch_size=2048, verbose=0), y_tr_raw,
                fnn_tl.predict(X_va_sc, batch_size=2048, verbose=0), y_va,
                fnn_tl.predict(X_te_sc, batch_size=2048, verbose=0), y_te, class_names,
            )
            res_tl["epochs_run"] = int(unfreeze_ep + len(h_fine.history["loss"]))
            res_tl["ae_final_val_mse"] = round(float(min(ae_hist.history["val_loss"])), 5)
            results.append(res_tl)
            print(f"      [FNN-TL | {aug_key:12s}] {tl_sec:5.1f}s | Raw F1={res_tl['raw_val_macro_f1']:.4f} | Cal Val F1={res_tl['val_macro_f1']:.4f} | Test F1={res_tl['test_macro_f1']:.4f} | AE MSE={res_tl['ae_final_val_mse']:.5f}")

        df_res = pd.DataFrame(results)
        df_res["overfit_gap_pct"] = ((df_res["train_acc"] - df_res["val_acc"]) * 100).round(2)

        # Seleksi model terbaik TANPA mengintip Test set: Val Macro F1 tertinggi (tie-breaker: Val Log Loss)
        best_row = df_res.sort_values(["val_macro_f1", "val_logloss"], ascending=[False, True]).iloc[0]
        all_arch = ["FNN-TL (Transfer Learning)", "FNN (Keras)", "HistGradientBoosting", "Random Forest"]
        prefix_map = {
            "FNN-TL (Transfer Learning)": ("fnn_tl_", ".keras"),
            "FNN (Keras)": ("fnn_", ".keras"),
            "HistGradientBoosting": ("hgb_", ".pkl"),
            "Random Forest": ("rf_", ".pkl"),
        }
        aug_only = df_res[df_res["aug_key"] != "Baseline"]
        best_per_model = {}
        file_map = {}
        mult_map = {}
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

        se_acc = math.sqrt((1 / 3) * (2 / 3) / len(y_te))
        station_catalog = {}
        for (city, ln), g in route_stats.groupby(["City", "Railway_Line"]):
            station_catalog.setdefault(city, {})[ln] = {
                "from_stations": sorted(g["From_Station"].unique().tolist()),
                "pairs": sorted(g[["From_Station", "To_Station"]].values.tolist()),
            }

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
                "avg_pax_per_hour_line": round(float(df["Passengers"].sum() / (365 * 24 * max(1, len(lines)))), 2),
            },
        }
        best_info = {
            "selection_criterion": "Validation Macro F1-Score tertinggi (Kalibrasi Train-Only, tie-breaker: Validation Log Loss terendah)",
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
            json.dump(df_res.replace({np.nan: None}).to_dict(orient="records"), f, indent=2)
        with open("models/best_model_info.json", "w", encoding="utf-8") as f:
            json.dump(best_info, f, indent=2)
        with open("models/fnn_histories.json", "w", encoding="utf-8") as f:
            json.dump(fnn_histories, f, indent=2)
        with open("models/tl_histories.json", "w", encoding="utf-8") as f:
            json.dump(tl_histories, f, indent=2)

        print("[6/6] Menyimpan 5 grafik evaluasi ke assets/...")
        save_training_charts(fnn_histories, tl_histories, best_info, df_res, route_stats, agg, class_names, block_hours)

        print(f"\nSelesai dalam {time.time() - t0_all:.1f} detik!")
        print(f"  -> Level        : route_block ({args.granularity}, target={args.target_mode}, {len(FEATURES)} fitur dari 13 kolom)")
        print(f"  -> Model Aktif  : {best_info['best_model']} | {best_info['best_augmentation']}")
        print(f"  -> Multipliers  : {best_info['macro_f1_multipliers']}")
        print(f"  -> Val Macro F1 : {best_info['val_macro_f1']:.4f} (raw={best_info['raw_val_macro_f1']:.4f}, v3={best_info['v3_baseline_val_macro_f1']:.4f})")
        print(f"  -> Test Macro F1: {best_info['test_macro_f1']:.4f} (Test Acc={best_info['test_acc']*100:.2f}%, Gap={best_info['overfit_gap_pct']:.2f}%)")
    finally:
        os.chdir(orig_cwd)


if __name__ == "__main__":
    main()
