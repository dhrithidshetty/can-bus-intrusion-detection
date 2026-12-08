import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("figs", exist_ok=True)
files = {
    "Attack-free":   ("attackfree_parsed.csv", None),
    "DoS":           ("dos_parsed.csv", "label"),
    "Fuzzy":         ("fuzzy_parsed.csv", "label"),
    "Impersonation": ("imp_features.csv", "label"),
}
data = {}
for name, (path, lab) in files.items():
    d = pd.read_csv(path, usecols=["timestamp", "can_id", "dlc"] + ([lab] if lab else []))
    d["timestamp"] = d["timestamp"] - d["timestamp"].min()
    if not lab: d["label"] = 0
    data[name] = d

# ---- table: dataset overview ----
rows = []
for name, d in data.items():
    rows.append({"dataset": name, "messages": len(d), "duration_s": round(d.timestamp.max(), 1),
                 "unique_IDs": d.can_id.nunique(), "msgs_per_s": round(len(d) / d.timestamp.max()),
                 "attack_msgs": int(d.label.sum()), "attack_%": round(100 * d.label.mean(), 2)})
overview = pd.DataFrame(rows)
overview.to_csv("dataset_overview.csv", index=False)
print(overview.to_string(index=False))

# ---- Fig 12: message rate over time, all four files ----
fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharey=True)
for ax, (name, d) in zip(axes.ravel(), data.items()):
    sec = d.timestamp.astype(int)
    tot = d.groupby(sec).size(); att = d[d.label == 1].groupby(sec[d.label == 1]).size().reindex(tot.index, fill_value=0)
    ax.plot(tot.index, tot.values, color="gray", label="all")
    if d.label.sum() > 0: ax.plot(att.index, att.values, color="red", label="attack")
    ax.set_title(name); ax.set_xlabel("Time (s)"); ax.set_ylabel("msgs/s")
    if d.label.sum() > 0: ax.legend()
plt.tight_layout(); plt.savefig("figs/12_rate_all_files.png", dpi=150); plt.close()

# ---- Fig 13: attack share per file ----
fig, ax = plt.subplots(figsize=(7, 4))
share = overview.set_index("dataset")["attack_%"]
ax.bar(share.index, share.values, color=["tab:gray", "tab:red", "tab:orange", "tab:purple"])
for i, v in enumerate(share.values): ax.text(i, v + 1, f"{v:.1f}%", ha="center")
ax.set_ylabel("Attack messages (%)"); ax.set_title("Share of attack messages in each file"); ax.set_ylim(0, 70)
plt.tight_layout(); plt.savefig("figs/13_attack_share.png", dpi=150); plt.close()

# ---- Fig 14: what each attack looks like ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
# (a) DoS: share of the most frequent IDs, attack-free vs DoS
for name, color in [("Attack-free", "tab:gray"), ("DoS", "tab:red")]:
    s = data[name].can_id.value_counts(normalize=True).head(5)
    axes[0].bar([f"{name}\n0x{i:03x}" for i in s.index], s.values * 100, color=color)
axes[0].set_ylabel("% of all messages"); axes[0].set_title("DoS: one ID floods the bus")
axes[0].tick_params(axis="x", labelsize=7)
# (b) Fuzzy: payload entropy normal vs attack
fz = pd.read_csv("fuzzy_features.csv", usecols=["label", "payload_entropy"])
for lbl, c, nm in [(0, "tab:blue", "Normal"), (1, "tab:orange", "Fuzzy attack")]:
    axes[1].hist(fz.loc[fz.label == lbl, "payload_entropy"], bins=40, alpha=0.6, color=c, label=nm, density=True)
axes[1].set_xlabel("Payload entropy (bits)"); axes[1].set_title("Fuzzy: payloads look random"); axes[1].legend()
# (c) Impersonation: 0x164 inter-arrival time
im = pd.read_csv("imp_features.csv", usecols=["can_id", "label", "dt_same_id"])
im = im[(im.can_id == 0x164) & (im.dt_same_id > 0)]
for lbl, c, nm in [(0, "tab:blue", "Legitimate 0x164"), (1, "tab:purple", "Spoofed 0x164")]:
    axes[2].hist(np.log10(im.loc[im.label == lbl, "dt_same_id"] * 1000), bins=60, alpha=0.6, color=c, label=nm, density=True)
axes[2].set_xlabel("log10(time since previous 0x164, ms)"); axes[2].set_title("Impersonation: spoofed messages arrive early"); axes[2].legend()
plt.tight_layout(); plt.savefig("figs/14_attack_signatures.png", dpi=150); plt.close()
print("\nSaved figs 12-14 and dataset_overview.csv")