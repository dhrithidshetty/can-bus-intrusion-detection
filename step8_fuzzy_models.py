import time
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix)

df = pd.read_csv("fuzzy_features.csv")
B = [f"d{i}" for i in range(8)]

timing  = ["dlc", "dt_prev", "dt_same_id", "bytes_changed", "id_count_win", "win_mean_dt", "win_std_dt"]
payload = ["payload_entropy", "n_unique_bytes", "byte_mean", "byte_std", "n_zero_bytes"]
FEATURE_SETS = {
    "1_full":            ["can_id"] + B + timing + payload + ["payload_seen_before"],
    "2_context":         timing + payload,
    "3_context_novelty": timing + payload + ["payload_seen_before"],
    "4_timing_only":     ["dlc", "dt_prev", "win_mean_dt", "win_std_dt"],
}
MODELS = {
    "LogisticReg":  lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
    "DecisionTree": lambda: DecisionTreeClassifier(max_depth=10, random_state=42),
    "RandomForest": lambda: RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42),
    "GradBoost":    lambda: HistGradientBoostingClassifier(random_state=42),
}

n = int(len(df) * 0.7)
train, test = df.iloc[:n], df.iloc[n:]
y_tr, y_te = train["label"], test["label"]
print("train attack share:", round(y_tr.mean(), 3), "| test attack share:", round(y_te.mean(), 3))

rows = []
for fs_name, feats in FEATURE_SETS.items():
    for m_name, make in MODELS.items():
        model = make().fit(train[feats], y_tr)
        t0 = time.time(); pred = model.predict(test[feats])
        infer_us = (time.time() - t0) / len(test) * 1e6
        prob = model.predict_proba(test[feats])[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
        rows.append({"features": fs_name, "model": m_name,
                     "precision": precision_score(y_te, pred), "recall": recall_score(y_te, pred),
                     "f1": f1_score(y_te, pred), "roc_auc": roc_auc_score(y_te, prob),
                     "FPR": fp / (fp + tn), "FNR": fn / (fn + tp), "us_per_msg": infer_us})
        print("done:", fs_name, "/", m_name, flush=True)

res = pd.DataFrame(rows).round(4)
res.to_csv("fuzzy_results.csv", index=False)
pd.set_option("display.width", 200)
print("\n", res.to_string(index=False))

rf = RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42)
f2 = FEATURE_SETS["2_context"]; rf.fit(train[f2], y_tr)
print("\nRF importance (set 2_context):")
for f, v in sorted(zip(f2, rf.feature_importances_), key=lambda x: -x[1]):
    print(f"  {f:16s} {v:.3f}")