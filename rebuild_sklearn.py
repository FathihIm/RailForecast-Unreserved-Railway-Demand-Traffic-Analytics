import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

SEED = 42
agg = pd.read_csv("data/agg_demand.csv")
lines = sorted(agg["Railway_Line"].unique().tolist())

agg["Is_Weekend"] = agg["DayOfWeek"].isin([5, 6]).astype(int)
agg["Is_Peak_Hour"] = agg["Hour"].isin([7, 8, 9, 10, 17, 18, 19, 20]).astype(int)
agg["Hour_Sin"] = np.sin(2 * np.pi * agg["Hour"] / 24.0)
agg["Hour_Cos"] = np.cos(2 * np.pi * agg["Hour"] / 24.0)
agg["Month_Sin"] = np.sin(2 * np.pi * agg["MonthNum"] / 12.0)
agg["Month_Cos"] = np.cos(2 * np.pi * agg["MonthNum"] / 12.0)
agg["Dow_Sin"] = np.sin(2 * np.pi * agg["DayOfWeek"] / 7.0)
agg["Dow_Cos"] = np.cos(2 * np.pi * agg["DayOfWeek"] / 7.0)
agg["City_Mumbai"] = (agg["City"] == "Mumbai").astype(int)
for line in lines:
    agg[f"Line_{line}"] = (agg["Railway_Line"] == line).astype(int)

FEATURES = [
    "MonthNum", "DayOfMonth", "DayOfWeek", "DayOfYear", "Week", "Hour",
    "Is_Weekend", "Is_Peak_Hour",
    "Hour_Sin", "Hour_Cos", "Month_Sin", "Month_Cos", "Dow_Sin", "Dow_Cos",
    "City_Mumbai", "Line_Central", "Line_Harbour", "Line_Pune", "Line_Western",
]
CONT_IDX = [FEATURES.index(c) for c in ["Hour_Sin", "Hour_Cos", "Month_Sin", "Month_Cos", "Dow_Sin", "Dow_Cos"]]

train_val_idx, test_idx = train_test_split(agg.index, test_size=0.20, random_state=SEED, shuffle=True)
train_idx, val_idx = train_test_split(train_val_idx, test_size=0.20, random_state=SEED, shuffle=True)

X_tr_raw = agg.loc[train_idx, FEATURES].values.astype(np.float32)
y_tr_raw = agg.loc[train_idx, "Demand_Class"].values.astype(np.int32)
X_va_raw = agg.loc[val_idx, FEATURES].values.astype(np.float32)
y_va = agg.loc[val_idx, "Demand_Class"].values.astype(np.int32)
X_te_raw = agg.loc[test_idx, FEATURES].values.astype(np.float32)
y_te = agg.loc[test_idx, "Demand_Class"].values.astype(np.int32)

scaler = StandardScaler()
X_tr_sc = scaler.fit_transform(X_tr_raw).astype(np.float32)
X_va_sc = scaler.transform(X_va_raw).astype(np.float32)
X_te_sc = scaler.transform(X_te_raw).astype(np.float32)
joblib.dump(scaler, "models/scaler.pkl")

rng = np.random.default_rng(SEED)
classes, counts = np.unique(y_tr_raw, return_counts=True)
max_c = counts.max()
X_list, y_list = [X_tr_sc], [y_tr_raw]
for cls, cnt in zip(classes, counts):
    n_gen = max_c - cnt
    if n_gen <= 0:
        continue
    X_cls = X_tr_sc[y_tr_raw == cls]
    _, idx = NearestNeighbors(n_neighbors=6).fit(X_cls).kneighbors(X_cls)
    idx = idx[:, 1:]
    chosen = rng.integers(0, len(X_cls), size=n_gen)
    neigh = idx[chosen, rng.integers(0, 5, size=n_gen)]
    lam = rng.random((n_gen, 1))
    synth = X_cls[chosen] + lam * (X_cls[neigh] - X_cls[chosen])
    X_list.append(synth.astype(np.float32))
    y_list.append(np.full(n_gen, cls, dtype=np.int32))
X_tr_smote, y_tr_smote = np.vstack(X_list), np.concatenate(y_list)

rng2 = np.random.default_rng(SEED)
X_jit = X_tr_smote.copy()
X_jit[:, CONT_IDX] += rng2.normal(0, 0.05, size=(len(X_jit), len(CONT_IDX))).astype(np.float32)
X_tr_sj = np.vstack([X_tr_smote, X_jit])
y_tr_sj = np.concatenate([y_tr_smote, y_tr_smote])

for aug_key, X_tr, y_tr in [
    ("Baseline", X_tr_sc, y_tr_raw),
    ("SMOTE", X_tr_smote, y_tr_smote),
    ("SMOTE_Jitter", X_tr_sj, y_tr_sj),
]:
    rf = RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=20, random_state=SEED, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    joblib.dump(rf, f"models/rf_{aug_key}.pkl")
    print(f"rf_{aug_key}.pkl OK | val_f1={f1_score(y_va, rf.predict_proba(X_va_sc).argmax(1), average='macro'):.4f} | test_f1={f1_score(y_te, rf.predict_proba(X_te_sc).argmax(1), average='macro'):.4f}")

    hgb = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.05, max_depth=5, min_samples_leaf=40,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
        n_iter_no_change=10, random_state=SEED,
    )
    hgb.fit(X_tr, y_tr)
    joblib.dump(hgb, f"models/hgb_{aug_key}.pkl")
    print(f"hgb_{aug_key}.pkl OK | val_f1={f1_score(y_va, hgb.predict_proba(X_va_sc).argmax(1), average='macro'):.4f} | test_f1={f1_score(y_te, hgb.predict_proba(X_te_sc).argmax(1), average='macro'):.4f}")
