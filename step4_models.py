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

df = pd.read_csv("dos_features.csv")

byte_cols = [f"d{i}" for i in range(8)]
FEATURE_SETS = {
    "1_full":    ["can_id", "dlc"] + byte_cols +
                 ["dt_prev", "dt_same_id", "bytes_changed", "id_count_win",
                  "win_mean_dt", "win_std_dt"],
    "2_context": ["dlc", "dt_prev", "dt_same_id", "bytes_changed",
                  "id_count_win", "win_mean_dt", "win_std_dt"],
    "3_timing":  ["dlc", "dt_prev", "win_mean_dt", "win_std_dt"],
}

MODELS = {
    "LogisticReg":  lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
    "DecisionTree": lambda: DecisionTreeClassifier(max_depth=10, random_state=42),
    "RandomForest": lambda: RandomForestClassifier(n_estimators=100, max_depth=12,
                                                   n_jobs=-1, random_state=42),
    "GradBoost":    lambda: HistGradientBoostingClassifier(random_state=42),
}

# Time-based split: first 70% of the capture = train, last 30% = test
n = int(len(df) * 0.7)
train, test = df.iloc[:n], df.iloc[n:]
y_tr, y_te = train["label"], test["label"]

rows = []
for fs_name, feats in FEATURE_SETS.items():
    for m_name, make in MODELS.items():
        model = make()
        model.fit(train[feats], y_tr)

        t0 = time.time()
        pred = model.predict(test[feats])
        infer_us = (time.time() - t0) / len(test) * 1e6   # microseconds/message
        prob = model.predict_proba(test[feats])[:, 1]

        tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
        rows.append({
            "features": fs_name, "model": m_name,
            "precision": precision_score(y_te, pred),
            "recall": recall_score(y_te, pred),
            "f1": f1_score(y_te, pred),
            "roc_auc": roc_auc_score(y_te, prob),
            "FPR": fp / (fp + tn),
            "FNR": fn / (fn + tp),
            "us_per_msg": infer_us,
        })
        print(f"done: {fs_name} / {m_name}")

res = pd.DataFrame(rows).round(4)
res.to_csv("dos_results.csv", index=False)
pd.set_option("display.width", 200)
print("\n", res.to_string(index=False))

# Feature importance of a Random Forest on the 'timing' set (the hard case)
rf = RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42)
rf.fit(train[FEATURE_SETS["3_timing"]], y_tr)
print("\nRF importance (timing-only):")
for f, v in sorted(zip(FEATURE_SETS["3_timing"], rf.feature_importances_), key=lambda x: -x[1]):
    print(f"  {f:12s} {v:.3f}")