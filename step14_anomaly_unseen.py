import time
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, recall_score, precision_score

df = pd.read_pickle("all_features.pkl")
FEATS = ["dt_prev", "win_mean_dt", "win_std_dt",
         "dlc", "dt_same_id", "bytes_changed", "bytes_changed_lag2", "id_count_win",
         "payload_entropy", "n_unique_bytes", "byte_mean", "byte_std", "n_zero_bytes"]
LOGCOLS = ["dt_prev", "win_mean_dt", "win_std_dt", "dt_same_id"]
X = df[FEATS].copy()
for c in LOGCOLS:                      # time gaps are tiny and skewed -> log scale
    X[c] = np.log10(X[c].clip(lower=0) + 1e-6)
df = pd.concat([df[["cls", "source", "order"]], X], axis=1)

ATTACKS = {"dos": 1, "fuzzy": 2, "imp": 3}
train = df[df["order"] < 0.7]; test = df[df["order"] >= 0.7]

# ================= Part 1: anomaly detection (trained on NORMAL traffic only) =================
norm_tr = train[train.cls == 0].groupby("source").sample(n=60000, random_state=0)
scaler = StandardScaler().fit(norm_tr[FEATS])
Xn = scaler.transform(norm_tr[FEATS])

t0 = time.time()
iso = IsolationForest(n_estimators=100, random_state=0, n_jobs=-1).fit(Xn)
print(f"IsolationForest trained in {time.time()-t0:.1f}s")
t0 = time.time()
ae = MLPRegressor(hidden_layer_sizes=(8, 4, 8), max_iter=60, random_state=0).fit(Xn, Xn)
print(f"Autoencoder trained in {time.time()-t0:.1f}s")

def score_iso(Z): return -iso.score_samples(Z)                       # higher = more anomalous
def score_ae(Z):  return ((ae.predict(Z) - Z) ** 2).mean(axis=1)     # reconstruction error

detectors = {"IsolationForest": score_iso, "Autoencoder": score_ae}
thr = {k: np.quantile(f(Xn), 0.99) for k, f in detectors.items()}    # threshold = 99th pct of normal training scores

rows = []
for atk, cid in ATTACKS.items():
    te = test[(test.source == atk)]
    y = (te.cls == cid).astype(int).values
    Z = scaler.transform(te[FEATS])
    for name, f in detectors.items():
        s = f(Z); pred = (s > thr[name]).astype(int)
        rows.append({"attack": atk, "method": name + " (normal-only)",
                     "recall": recall_score(y, pred), "FPR": ((pred == 1) & (y == 0)).sum() / (y == 0).sum(),
                     "precision": precision_score(y, pred, zero_division=0), "f1": f1_score(y, pred),
                     "roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s)})

# ================= Part 2: unseen-attack test (supervised, one attack held out) =================
def sample_cls(d, k, n): return d[d.cls == k].sample(n=min(n, (d.cls == k).sum()), random_state=1)
def make_rf(): return RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42)

for atk, cid in ATTACKS.items():
    te = test[(test.source == atk)]; y = (te.cls == cid).astype(int).values
    others = [c for c in ATTACKS.values() if c != cid]
    for label, attack_ids in [("RF, attack UNSEEN in training", others), ("RF, attack seen in training", others + [cid])]:
        parts = [train[train.cls == 0].groupby("source").sample(n=40000, random_state=1)]
        parts += [sample_cls(train, k, 40000) for k in attack_ids]
        tr = pd.concat(parts); ytr = tr.cls.isin(attack_ids).astype(int)
        m = make_rf().fit(tr[FEATS], ytr)
        p = m.predict_proba(te[FEATS])[:, 1]; pred = (p > 0.5).astype(int)
        rows.append({"attack": atk, "method": label,
                     "recall": recall_score(y, pred), "FPR": ((pred == 1) & (y == 0)).sum() / (y == 0).sum(),
                     "precision": precision_score(y, pred, zero_division=0), "f1": f1_score(y, pred),
                     "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p)})

res = pd.DataFrame(rows).round(4)
res.to_csv("anomaly_unseen_results.csv", index=False)
pd.set_option("display.width", 220)
print("\n", res.sort_values(["attack", "method"]).to_string(index=False))