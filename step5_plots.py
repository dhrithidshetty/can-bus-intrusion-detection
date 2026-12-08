import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve, roc_auc_score

os.makedirs("figs", exist_ok=True)
df = pd.read_csv("dos_features.csv")
res = pd.read_csv("dos_results.csv")

byte_cols = [f"d{i}" for i in range(8)]
FEATURE_SETS = {
    "1_full":    ["can_id", "dlc"] + byte_cols +
                 ["dt_prev", "dt_same_id", "bytes_changed", "id_count_win",
                  "win_mean_dt", "win_std_dt"],
    "2_context": ["dlc", "dt_prev", "dt_same_id", "bytes_changed",
                  "id_count_win", "win_mean_dt", "win_std_dt"],
    "3_timing":  ["dlc", "dt_prev", "win_mean_dt", "win_std_dt"],
}
n = int(len(df) * 0.7)
train, test = df.iloc[:n], df.iloc[n:]
y_tr, y_te = train["label"], test["label"]

# ---- 1) Confusion matrices (Decision Tree, one per feature set) ----
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, (name, feats) in zip(axes, FEATURE_SETS.items()):
    dt = DecisionTreeClassifier(max_depth=10, random_state=42).fit(train[feats], y_tr)
    ConfusionMatrixDisplay.from_estimator(
        dt, test[feats], y_te, display_labels=["Normal", "DoS"],
        cmap="Blues", ax=ax, colorbar=False, values_format="d")
    ax.set_title(f"Decision Tree – {name}")
plt.tight_layout(); plt.savefig("figs/05_confusion_matrices.png", dpi=150); plt.close()

# ---- 2) F1 and FPR comparison across feature sets and models ----
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, metric in zip(axes, ["f1", "FPR"]):
    pivot = res.pivot(index="model", columns="features", values=metric)
    pivot.plot.bar(ax=ax, rot=20)
    ax.set_title(metric.upper() + " by model and feature set"); ax.set_ylabel(metric)
plt.tight_layout(); plt.savefig("figs/06_model_comparison.png", dpi=150); plt.close()

# ---- 3) ROC curve, timing-only features (the hard case) ----
feats = FEATURE_SETS["3_timing"]
rf = RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42)
rf.fit(train[feats], y_tr)
prob = rf.predict_proba(test[feats])[:, 1]
fpr, tpr, _ = roc_curve(y_te, prob)
plt.figure(figsize=(5, 5))
plt.plot(fpr, tpr, label=f"Random Forest (AUC={roc_auc_score(y_te, prob):.2f})")
plt.plot([0, 1], [0, 1], "k--", label="Random guess")
plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
plt.title("ROC – timing-only features"); plt.legend()
plt.tight_layout(); plt.savefig("figs/07_roc_timing.png", dpi=150); plt.close()

# ---- 4) Report table (markdown) ----
print(res.to_markdown(index=False))
print("\nSaved figs 05-07")