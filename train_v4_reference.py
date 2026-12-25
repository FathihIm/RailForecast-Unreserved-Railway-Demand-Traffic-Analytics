r"""
train_v4_reference.py — Skrip referensi training RailForecast v4
----------------------------------------------------------------
CATATAN PENTING:
File ini diberi nama `train_v4_reference.py` agar TIDAK menimpa `train.py` milikmu
yang sudah berjalan di D:\railforecast.

Jika suatu saat ingin melatih ulang dengan pipeline v4 referensi (fitur level rute
6 jam, train-only route_profiles tanpa leakage, 12 model: RF/HGB/FNN/FNN-TL ×
Baseline/SMOTE/Jitter 2x, Denoising Autoencoder Transfer Learning, kalibrasi Macro F1,
8 CSV EDA di data/, 4 grafik PNG di assets/):

    python train_v4_reference.py --input "D:\railforecast\data\Uts_Data.csv" --output-dir "D:\railforecast"
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    HAS_TF = True
except Exception:
    HAS_TF = False


CLASS_NAMES = ["Low", "Medium", "High"]
SEED = 42


def parse_hour(series: pd.Series) -> pd.Series:
    def _h(x):
        s = str(x).strip()
        try:
            if ":" in s:
                return int(s.split(":")[0]) % 24
            return int(pd.to_datetime(s).hour)
        except Exception:
            return 8
    return series.apply(_h).astype(int)


def aggregate_route_6h(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()
    df["Date_dt"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date_dt"]).copy()
    df["Hour"] = parse_hour(df["Time"])
    df["Time_Bucket"] = df["Hour"] // 6
    df["Month"] = pd.to_numeric(df.get("Month", df["Date_dt"].dt.month), errors="coerce").fillna(df["Date_dt"].dt.month).astype(int)
    df["Week"] = pd.to_numeric(df.get("Week", df["Date_dt"].dt.isocalendar().week), errors="coerce").fillna(df["Date_dt"].dt.isocalendar().week).astype(int)
    df["DayOfWeek"] = df["Date_dt"].dt.dayofweek
    df["Is_Weekend"] = (df["DayOfWeek"] >= 5).astype(int)
    df["Passengers"] = pd.to_numeric(df["Passengers"], errors="coerce").fillna(0.0)
    df["Total_Fare"] = pd.to_numeric(df["Total_Fare"], errors="coerce").fillna(0.0)
    df["Route_Key"] = df["From_Station"].astype(str).str.strip() + "|" + df["To_Station"].astype(str).str.strip()

    group_cols = ["Date_dt", "Time_Bucket", "From_Station", "To_Station", "Railway_Line", "City", "Route_Key", "Month", "Week", "DayOfWeek", "Is_Weekend"]
    agg = df.groupby(group_cols, as_index=False).agg(
        Total_Passengers=("Passengers", "sum"),
        Avg_Passengers=("Passengers", "mean"),
        Total_Fare=("Total_Fare", "sum"),
        Avg_Fare=("Total_Fare", "mean"),
        Tx_Count=("Booking_ID", "count") if "Booking_ID" in df.columns else ("Passengers", "count"),
        Ticket_Type_Mode=("Ticket_Type", lambda s: s.mode().iloc[0] if len(s.mode()) else "Unknown"),
        Booking_Mode_Mode=("Booking_Mode", lambda s: s.mode().iloc[0] if len(s.mode()) else "Unknown"),
        Payment_Type_Mode=("Payment_Type", lambda s: s.mode().iloc[0] if len(s.mode()) else "Unknown"),
    )
    agg["Date"] = agg["Date_dt"].dt.strftime("%Y-%m-%d")
    agg["Fare_Per_Passenger"] = agg["Total_Fare"] / agg["Total_Passengers"].replace(0, 1.0)
    return agg.sort_values(["Date_dt", "Time_Bucket", "Route_Key"]).reset_index(drop=True)


def build_features(agg: pd.DataFrame, route_profiles: Dict[str, Dict[str, float]], global_prof: Dict[str, float], top_cats: Dict[str, List[str]]) -> pd.DataFrame:
    feat = pd.DataFrame(index=agg.index)
    feat["Time_Bucket"] = agg["Time_Bucket"].astype(float)
    feat["Month"] = agg["Month"].astype(float)
    feat["Week"] = agg["Week"].astype(float)
    feat["DayOfWeek"] = agg["DayOfWeek"].astype(float)
    feat["Is_Weekend"] = agg["Is_Weekend"].astype(float)
    feat["Quarter"] = agg["Date_dt"].dt.quarter.astype(float)
    feat["Day"] = agg["Date_dt"].dt.day.astype(float)
    feat["Is_Peak"] = agg["Time_Bucket"].isin([1, 2, 3]).astype(float)
    feat["Bucket_sin"] = np.sin(2 * math.pi * agg["Time_Bucket"] / 4.0)
    feat["Bucket_cos"] = np.cos(2 * math.pi * agg["Time_Bucket"] / 4.0)
    feat["Month_sin"] = np.sin(2 * math.pi * agg["Month"] / 12.0)
    feat["Month_cos"] = np.cos(2 * math.pi * agg["Month"] / 12.0)
    feat["DOW_sin"] = np.sin(2 * math.pi * agg["DayOfWeek"] / 7.0)
    feat["DOW_cos"] = np.cos(2 * math.pi * agg["DayOfWeek"] / 7.0)
    feat["Week_sin"] = np.sin(2 * math.pi * agg["Week"] / 52.0)
    feat["Week_cos"] = np.cos(2 * math.pi * agg["Week"] / 52.0)

    for k, dv in global_prof.items():
        feat[k] = [route_profiles.get(rk, {}).get(k, dv) for rk in agg["Route_Key"]]

    for col, vals in top_cats.items():
        src_col = f"{col}_Mode" if f"{col}_Mode" in agg.columns else col
        for v in vals:
            feat[f"{col}_{v}"] = (agg[src_col].astype(str) == v).astype(float)

    return feat.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def tune_macro_f1_multipliers(probs_val: np.ndarray, y_val: np.ndarray, n_iters: int = 250) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    best_m = np.ones(probs_val.shape[1], dtype=float)
    best_f1 = f1_score(y_val, np.argmax(probs_val, axis=1), average="macro")
    for _ in range(n_iters):
        cand = np.clip(best_m + rng.normal(0, 0.18, size=probs_val.shape[1]), 0.4, 2.2)
        score = f1_score(y_val, np.argmax(probs_val * cand, axis=1), average="macro")
        if score > best_f1:
            best_f1 = score
            best_m = cand
    return np.round(best_m, 4)


def augment_jitter_2x(X: np.ndarray, y: np.ndarray, noise_std: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    std = np.std(X, axis=0, keepdims=True)
    X_jit = X + rng.normal(0, noise_std, size=X.shape) * np.where(std > 0, std, 1.0)
    return np.vstack([X, X_jit]), np.concatenate([y, y])


def build_fnn(input_dim: int, n_classes: int):
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.25),
        layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def build_fnn_tl(X_train_scaled: np.ndarray, y_train: np.ndarray, X_val_scaled: np.ndarray, y_val: np.ndarray, n_classes: int):
    inp = layers.Input(shape=(X_train_scaled.shape[1],))
    noisy = layers.GaussianNoise(0.1)(inp)
    h1 = layers.Dense(128, activation="relu")(noisy)
    bottleneck = layers.Dense(64, activation="relu", name="dae_latent")(h1)
    dec = layers.Dense(128, activation="relu")(bottleneck)
    recon = layers.Dense(X_train_scaled.shape[1], activation="linear")(dec)

    dae = keras.Model(inp, recon)
    dae.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    dae.fit(X_train_scaled, X_train_scaled, epochs=12, batch_size=64, verbose=0)

    encoder = keras.Model(inp, bottleneck)
    cls_in = layers.Input(shape=(X_train_scaled.shape[1],))
    z = encoder(cls_in)
    z = layers.Dropout(0.3)(z)
    z = layers.Dense(32, activation="relu")(z)
    out = layers.Dense(n_classes, activation="softmax")(z)
    clf = keras.Model(cls_in, out)
    clf.compile(optimizer=keras.optimizers.Adam(5e-4), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    clf.fit(
        X_train_scaled, y_train,
        validation_data=(X_val_scaled, y_val),
        epochs=18, batch_size=64, verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)],
    )
    return clf


def main():
    parser = argparse.ArgumentParser(description="RailForecast v4 Reference Training Pipeline")
    parser.add_argument("--input", required=True, help="Path ke Uts_Data.csv")
    parser.add_argument("--output-dir", default=".", help="Folder tujuan output (models/, data/, assets/)")
    args = parser.parse_args()

    out_root = Path(args.output_dir)
    models_dir = out_root / "models"
    data_dir = out_root / "data"
    assets_dir = out_root / "assets"
    for d in (models_dir, data_dir, assets_dir):
        d.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(args.input)
    agg = aggregate_route_6h(df_raw)

    n = len(agg)
    n_tr = int(n * 0.70)
    n_va = int(n * 0.85)
    tr_df = agg.iloc[:n_tr].copy()
    va_df = agg.iloc[n_tr:n_va].copy()
    te_df = agg.iloc[n_va:].copy()

    q1 = float(tr_df["Total_Passengers"].quantile(1 / 3))
    q2 = float(tr_df["Total_Passengers"].quantile(2 / 3))

    def assign_cls(s):
        return np.where(s <= q1, 0, np.where(s <= q2, 1, 2))

    y_tr = assign_cls(tr_df["Total_Passengers"])
    y_va = assign_cls(va_df["Total_Passengers"])
    y_te = assign_cls(te_df["Total_Passengers"])
    agg["Demand_Class"] = [CLASS_NAMES[i] for i in assign_cls(agg["Total_Passengers"])]

    prof_agg = tr_df.groupby("Route_Key").agg(
        rp_pax_mean=("Total_Passengers", "mean"),
        rp_pax_std=("Total_Passengers", "std"),
        rp_pax_median=("Total_Passengers", "median"),
        rp_pax_max=("Total_Passengers", "max"),
        rp_fare_mean=("Avg_Fare", "mean"),
        rp_tx_mean=("Tx_Count", "mean"),
        rp_fpp_mean=("Fare_Per_Passenger", "mean"),
        rp_weekend_ratio=("Is_Weekend", "mean"),
    ).fillna(0.0)
    route_profiles = {k: {c: float(row[c]) for c in prof_agg.columns} for k, row in prof_agg.iterrows()}
    global_prof = {c: float(prof_agg[c].median()) for c in prof_agg.columns}

    top_cats = {
        c: sorted(tr_df[f"{c}_Mode" if f"{c}_Mode" in tr_df.columns else c].astype(str).value_counts().head(8).index.tolist())
        for c in ("Railway_Line", "City", "Ticket_Type", "Booking_Mode", "Payment_Type")
    }

    X_tr_df = build_features(tr_df, route_profiles, global_prof, top_cats)
    X_va_df = build_features(va_df, route_profiles, global_prof, top_cats).reindex(columns=X_tr_df.columns, fill_value=0.0)
    X_te_df = build_features(te_df, route_profiles, global_prof, top_cats).reindex(columns=X_tr_df.columns, fill_value=0.0)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr_df.to_numpy(dtype=np.float32))
    X_va_s = scaler.transform(X_va_df.to_numpy(dtype=np.float32))
    X_te_s = scaler.transform(X_te_df.to_numpy(dtype=np.float32))
    joblib.dump(scaler, models_dir / "scaler.pkl")

    smote = SMOTE(random_state=SEED)
    X_tr_sm, y_tr_sm = smote.fit_resample(X_tr_s, y_tr)
    X_tr_jt, y_tr_jt = augment_jitter_2x(X_tr_s, y_tr)
    scenarios = {
        "base": (X_tr_s, y_tr),
        "smote": (X_tr_sm, y_tr_sm),
        "jitter2x": (X_tr_jt, y_tr_jt),
    }

    eval_rows = []
    cal_map = {}
    best_model_name = ""
    best_f1 = -1.0
    best_cm = None

    for scen, (Xs, ys) in scenarios.items():
        for mkey, clf in (
            ("rf", RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)),
            ("hgb", HistGradientBoostingClassifier(random_state=SEED, max_iter=200)),
        ):
            name = f"{mkey}_{scen}"
            clf.fit(Xs, ys)
            joblib.dump(clf, models_dir / f"{name}.pkl")
            pv = clf.predict_proba(X_va_s)
            pt = clf.predict_proba(X_te_s)
            mult = tune_macro_f1_multipliers(pv, y_va)
            cal_map[f"{name}.pkl"] = {"multipliers": mult.tolist()}
            raw_pred = np.argmax(pt, axis=1)
            cal_pred = np.argmax(pt * mult, axis=1)
            f1_cal = f1_score(y_te, cal_pred, average="macro")
            eval_rows.append({
                "Model": name,
                "Family": mkey.upper(),
                "Scenario": scen,
                "Accuracy_Raw": round(float(accuracy_score(y_te, raw_pred)), 4),
                "Macro_F1_Raw": round(float(f1_score(y_te, raw_pred, average="macro")), 4),
                "Accuracy_Cal": round(float(accuracy_score(y_te, cal_pred)), 4),
                "Macro_F1_Cal": round(float(f1_cal), 4),
            })
            if f1_cal > best_f1:
                best_f1 = f1_cal
                best_model_name = name
                best_cm = confusion_matrix(y_te, cal_pred)

        if HAS_TF:
            fnn_name = f"fnn_{scen}"
            fnn = build_fnn(Xs.shape[1], len(CLASS_NAMES))
            fnn.fit(Xs, ys, validation_data=(X_va_s, y_va), epochs=20, batch_size=64, verbose=0,
                    callbacks=[keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)])
            fnn.save(models_dir / f"{fnn_name}.keras")
            pv, pt = fnn.predict(X_va_s, verbose=0), fnn.predict(X_te_s, verbose=0)
            mult = tune_macro_f1_multipliers(pv, y_va)
            cal_map[f"{fnn_name}.keras"] = {"multipliers": mult.tolist()}
            raw_pred, cal_pred = np.argmax(pt, axis=1), np.argmax(pt * mult, axis=1)
            f1_cal = f1_score(y_te, cal_pred, average="macro")
            eval_rows.append({
                "Model": fnn_name, "Family": "FNN", "Scenario": scen,
                "Accuracy_Raw": round(float(accuracy_score(y_te, raw_pred)), 4),
                "Macro_F1_Raw": round(float(f1_score(y_te, raw_pred, average="macro")), 4),
                "Accuracy_Cal": round(float(accuracy_score(y_te, cal_pred)), 4),
                "Macro_F1_Cal": round(float(f1_cal), 4),
            })
            if f1_cal > best_f1:
                best_f1, best_model_name, best_cm = f1_cal, fnn_name, confusion_matrix(y_te, cal_pred)

            tl_name = f"fnn_tl_{scen}"
            tl = build_fnn_tl(Xs, ys, X_va_s, y_va, len(CLASS_NAMES))
            tl.save(models_dir / f"{tl_name}.keras")
            pv, pt = tl.predict(X_va_s, verbose=0), tl.predict(X_te_s, verbose=0)
            mult = tune_macro_f1_multipliers(pv, y_va)
            cal_map[f"{tl_name}.keras"] = {"multipliers": mult.tolist()}
            raw_pred, cal_pred = np.argmax(pt, axis=1), np.argmax(pt * mult, axis=1)
            f1_cal = f1_score(y_te, cal_pred, average="macro")
            eval_rows.append({
                "Model": tl_name, "Family": "FNN-TL", "Scenario": scen,
                "Accuracy_Raw": round(float(accuracy_score(y_te, raw_pred)), 4),
                "Macro_F1_Raw": round(float(f1_score(y_te, raw_pred, average="macro")), 4),
                "Accuracy_Cal": round(float(accuracy_score(y_te, cal_pred)), 4),
                "Macro_F1_Cal": round(float(f1_cal), 4),
            })
            if f1_cal > best_f1:
                best_f1, best_model_name, best_cm = f1_cal, tl_name, confusion_matrix(y_te, cal_pred)

    eval_df = pd.DataFrame(eval_rows).sort_values("Macro_F1_Cal", ascending=False)
    eval_df.to_csv(models_dir / "evaluation_summary.csv", index=False)

    meta = {
        "version": "4.0.0",
        "features": X_tr_df.columns.tolist(),
        "class_names": CLASS_NAMES,
        "thresholds": {"Low_max": round(q1, 2), "Medium_max": round(q2, 2)},
        "split_sizes": {"train": len(tr_df), "val": len(va_df), "test": len(te_df)},
        "raw_summary": {"rows": int(len(df_raw)), "columns": int(len(df_raw.columns)), "agg_rows": int(len(agg))},
        "route_profiles": route_profiles,
        "calibration": cal_map,
        "best_model": best_model_name,
    }
    with open(models_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    agg.to_csv(data_dir / "agg_demand.csv", index=False)
    agg.groupby(["From_Station", "To_Station"], as_index=False)["Total_Passengers"].sum().to_csv(data_dir / "eda_route_summary.csv", index=False)
    agg.groupby("Time_Bucket", as_index=False)["Total_Passengers"].agg(["sum", "mean", "count"]).reset_index().to_csv(data_dir / "eda_bucket_6h.csv", index=False)
    agg.groupby("Month", as_index=False)["Total_Passengers"].sum().to_csv(data_dir / "eda_monthly.csv", index=False)
    agg.groupby("Railway_Line", as_index=False)["Total_Passengers"].sum().to_csv(data_dir / "eda_railway_line.csv", index=False)
    agg.groupby("City", as_index=False)["Total_Passengers"].sum().to_csv(data_dir / "eda_city.csv", index=False)
    agg.groupby("Demand_Class", as_index=False).size().rename(columns={"size": "Count"}).to_csv(data_dir / "eda_class_dist.csv", index=False)
    df_raw.groupby("Payment_Type", as_index=False).size().rename(columns={"size": "Count"}).to_csv(data_dir / "eda_payment_type.csv", index=False)

    sns.set_theme(style="darkgrid")
    plt.figure(figsize=(8, 4.5))
    sns.barplot(data=eval_df, x="Model", y="Macro_F1_Cal", color="#E60012")
    plt.xticks(rotation=35, ha="right")
    plt.title("RailForecast v4 — Macro F1 (Calibrated)")
    plt.tight_layout()
    plt.savefig(assets_dir / "model_comparison_macro_f1.png", dpi=150)
    plt.close()

    if best_cm is not None:
        plt.figure(figsize=(5.5, 4.5))
        sns.heatmap(best_cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
        plt.title(f"Confusion Matrix — {best_model_name}")
        plt.ylabel("Actual")
        plt.xlabel("Predicted")
        plt.tight_layout()
        plt.savefig(assets_dir / "confusion_matrix_best.png", dpi=150)
        plt.close()

    plt.figure(figsize=(6, 4))
    agg["Demand_Class"].value_counts().reindex(CLASS_NAMES, fill_value=0).plot(
        kind="bar", color=["#009E49", "#F5C518", "#E60012"]
    )
    plt.title("Distribusi Kelas Kepadatan (6 Jam)")
    plt.tight_layout()
    plt.savefig(assets_dir / "demand_distribution.png", dpi=150)
    plt.close()

    piv = agg.pivot_table(index="Railway_Line", columns="Time_Bucket", values="Total_Passengers", aggfunc="mean", fill_value=0)
    plt.figure(figsize=(7, 4))
    sns.heatmap(piv, annot=True, fmt=".1f", cmap="YlOrRd")
    plt.title("Rata-rata Penumpang per Railway Line × Slot 6 Jam")
    plt.tight_layout()
    plt.savefig(assets_dir / "route_hourly_heatmap.png", dpi=150)
    plt.close()

    print(f"Selesai! Best model: {best_model_name} | Macro F1 Cal: {best_f1:.4f}")


if __name__ == "__main__":
    main()
