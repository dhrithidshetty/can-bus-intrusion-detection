import time
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix)

df = pd.read_csv("imp_features.csv")
B = [f"d{i}" for i in range(8)]
timing  = ["dlc", "dt_prev", "dt_same_id", "bytes_changed", "bytes_changed_lag2",
           "id_count_win", "win_mean_dt", "win_std_dt"]
payload = ["payload_entropy", "n_unique_bytes", "byte_mean", "byte_std", "n_zero_bytes"]
FEATURE_SETS = {
    "1_full":        ["can_id"] + B + timing + payload,
    "2_context":     timing + payload,
    "3_behaviour":   timing,
    "4_timing_only": ["dlc", "dt_prev", "win_mean_dt", "win_std_dt"],
}
MODELS = {
    "LogisticReg":  lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
    "DecisionTree": lambda: DecisionTreeClassifier(max_depth=10, random_state=42),
    "RandomForest": lambda: RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42),
    "GradBoost":    lambda: HistGradientBoostingClassifier(random_state=42),
}

# time-based split (first 70% train, last 30% test); test keeps the REAL class ratio
n = int(len(df) * 0.7)
train, test = df.iloc[:n], df.iloc[n:]
# balance the TRAIN set only: all attacks + 10x as many random normal messages
att = train[train.label == 1]
nor = train[train.label == 0].sample(n=10 * len(att), random_state=42)
train_bal = pd.concat([att, nor]).sort_index()
y_tr, y_te = train_bal["label"], test["label"]
print(f"train (balanced): {len(train_bal)} rows, {len(att)} attacks | test: {len(test)} rows, {int(y_te.sum())} attacks")

rows = []
for fs_name, feats in FEATURE_SETS.items():
    for m_name, make in MODELS.items():
        model = make().fit(train_bal[feats], y_tr)
        t0 = time.time(); pred = model.predict(test[feats])
        infer_us = (time.time() - t0) / len(test) * 1e6
        prob = model.predict_proba(test[feats])[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
        rows.append({"features": fs_name, "model": m_name,
                     "precision": precision_score(y_te, pred, zero_division=0),
                     "recall": recall_score(y_te, pred), "f1": f1_score(y_te, pred),
                     "pr_auc": average_precision_score(y_te, prob),
                     "roc_auc": roc_auc_score(y_te, prob),
                     "FP": fp, "FN": fn, "FPR": fp / (fp + tn), "us_per_msg": infer_us})
        print("done:", fs_name, "/", m_name, flush=True)

res = pd.DataFrame(rows).round(4)
res.to_csv("imp_results.csv", index=False)
pd.set_option("display.width", 220)
print("\n", res.to_string(index=False))

rf = RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42)
f2 = FEATURE_SETS["2_context"]; rf.fit(train_bal[f2], y_tr)
print("\nRF importance (2_context):")
for f, v in sorted(zip(f2, rf.feature_importances_), key=lambda x: -x[1])[:8]:
    print(f"  {f:20s} {v:.3f}")