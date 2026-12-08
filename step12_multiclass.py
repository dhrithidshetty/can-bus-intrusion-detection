import time
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, accuracy_score

df = pd.read_pickle("all_features.pkl")
B = [f"d{i}" for i in range(8)]
CLASSES = ["Normal", "DoS", "Fuzzy", "Impersonation"]

bus_timing = ["dt_prev", "win_mean_dt", "win_std_dt"]
per_id     = ["dlc", "dt_same_id", "bytes_changed", "bytes_changed_lag2", "id_count_win"]
payload    = ["payload_entropy", "n_unique_bytes", "byte_mean", "byte_std", "n_zero_bytes"]
FEATURE_SETS = {
    "A_full":          ["can_id"] + B + bus_timing + per_id + payload,
    "B_context":       bus_timing + per_id + payload,
    "C_no_bus_timing": per_id + payload,
}

# time-based split inside EACH file: first 70% train, last 30% test
train_all = df[df["order"] < 0.7]; test = df[df["order"] >= 0.7]
# balance TRAIN only: at most 40,000 rows per class
train = pd.concat([g.sample(n=min(len(g), 40000), random_state=42) for _, g in train_all.groupby("cls")])
y_tr, y_te = train["cls"], test["cls"]
print("train class counts:", train["cls"].value_counts().sort_index().to_dict())
print("test  class counts:", test["cls"].value_counts().sort_index().to_dict())

# ---------- diagnostic: can a model tell WHICH FILE a NORMAL message came from? ----------
nt = train_all[train_all.cls == 0].groupby("source").sample(n=30000, random_state=0)
ne = test[test.cls == 0].groupby("source").sample(n=10000, random_state=0)
for fs in ["B_context", "C_no_bus_timing"]:
    m = RandomForestClassifier(n_estimators=60, max_depth=12, n_jobs=-1, random_state=0)
    m.fit(nt[FEATURE_SETS[fs]], nt["source"])
    acc = accuracy_score(ne["source"], m.predict(ne[FEATURE_SETS[fs]]))
    print(f"source-file leakage check [{fs}]: accuracy {acc:.3f} (chance = 0.333)")

MODELS = {
    "LogisticReg":  lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
    "DecisionTree": lambda: DecisionTreeClassifier(max_depth=12, random_state=42),
    "RandomForest": lambda: RandomForestClassifier(n_estimators=100, max_depth=14, n_jobs=-1, random_state=42),
    "GradBoost":    lambda: HistGradientBoostingClassifier(random_state=42),
}

rows, cms = [], {}
for fs_name, feats in FEATURE_SETS.items():
    for m_name, make in MODELS.items():
        model = make().fit(train[feats], y_tr)
        t0 = time.time(); pred = model.predict(test[feats])
        infer_us = (time.time() - t0) / len(test) * 1e6
        p, r, f, _ = precision_recall_fscore_support(y_te, pred, labels=[0, 1, 2, 3], zero_division=0)
        rows.append({"features": fs_name, "model": m_name,
                     "macro_f1": f.mean(), "acc": accuracy_score(y_te, pred),
                     "f1_normal": f[0], "f1_dos": f[1], "f1_fuzzy": f[2], "f1_imp": f[3],
                     "rec_imp": r[3], "prec_imp": p[3], "us_per_msg": infer_us})
        cms[(fs_name, m_name)] = confusion_matrix(y_te, pred, labels=[0, 1, 2, 3])
        print("done:", fs_name, "/", m_name, flush=True)

res = pd.DataFrame(rows).round(4)
res.to_csv("multiclass_results.csv", index=False)
pd.set_option("display.width", 250)
print("\n", res.to_string(index=False))

best = res.sort_values("macro_f1", ascending=False).iloc[0]
print(f"\nBest: {best.features} / {best.model} - confusion matrix (rows=true, cols=pred; {CLASSES})")
print(cms[(best.features, best.model)])
bc = res[res.features == "C_no_bus_timing"].sort_values("macro_f1", ascending=False).iloc[0]
print(f"\nBest without bus timing: {bc.model} - confusion matrix")
print(cms[("C_no_bus_timing", bc.model)])
pd.to_pickle(cms, "multiclass_cms.pkl")