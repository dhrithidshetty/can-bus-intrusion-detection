import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("dos_parsed.csv")
os.makedirs("figs", exist_ok=True)
names = {0: "Normal", 1: "DoS"}

# ---- 1. Basic summary ----
print("Duration (s):", df.timestamp.max() - df.timestamp.min())
print("\nDLC by class:\n", pd.crosstab(df["dlc"], df["label"].map(names)))
print("\nUnique IDs  normal:", df[df.label == 0].can_id.nunique(),
      "| attack:", df[df.label == 1].can_id.nunique())

# ---- 2. Inter-arrival time (time since previous message on the bus) ----
df["dt"] = df["timestamp"].diff().fillna(0)
print("\nInter-arrival time (ms) by class:")
print((df.groupby("label")["dt"].describe().drop(columns="count") * 1000)
      .rename(index=names).round(3))

# ---- 3. Attack timeline: when are attacks present? ----
df["sec"] = df["timestamp"].astype(int)
per_sec = df.groupby("sec").agg(total=("label", "size"), attacks=("label", "sum"))
print("\nSeconds with any attack:", (per_sec.attacks > 0).sum(), "of", len(per_sec))

# ---- 4. Top normal IDs ----
top_ids = df[df.label == 0].can_id.value_counts().head(15)
print("\nTop 15 normal IDs (decimal -> hex):")
for k, v in top_ids.items():
    print(f"  {k:5d} -> 0x{k:03x} : {v}")

# ---- PLOTS ----
# a) class balance
fig, ax = plt.subplots(figsize=(4, 4))
df["label"].map(names).value_counts().plot.bar(ax=ax, color=["tab:red", "tab:blue"])
ax.set_title("Class distribution"); ax.set_ylabel("Messages")
plt.tight_layout(); plt.savefig("figs/01_class_balance.png", dpi=150); plt.close()

# b) message rate over time
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(per_sec.index, per_sec["total"], label="All messages/s", color="gray")
ax.plot(per_sec.index, per_sec["attacks"], label="Attack messages/s", color="red")
ax.set_xlabel("Time (s)"); ax.set_ylabel("Messages per second")
ax.set_title("Bus load over time"); ax.legend()
plt.tight_layout(); plt.savefig("figs/02_rate_over_time.png", dpi=150); plt.close()

# c) top normal IDs
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar([f"0x{i:03x}" for i in top_ids.index], top_ids.values, color="tab:blue")
ax.set_title("Top 15 normal CAN IDs"); ax.set_ylabel("Messages")
plt.tight_layout(); plt.savefig("figs/03_top_ids.png", dpi=150); plt.close()

# d) inter-arrival time distribution
fig, ax = plt.subplots(figsize=(8, 4))
for lbl in (0, 1):
    x = df.loc[(df.label == lbl) & (df.dt > 0), "dt"] * 1000
    ax.hist(np.log10(x), bins=100, alpha=0.6, label=names[lbl])
ax.set_xlabel("log10(inter-arrival time in ms)"); ax.set_ylabel("Count")
ax.set_title("Inter-arrival time: normal vs DoS"); ax.legend()
plt.tight_layout(); plt.savefig("figs/04_interarrival.png", dpi=150); plt.close()

print("\nFigures saved in ./figs")