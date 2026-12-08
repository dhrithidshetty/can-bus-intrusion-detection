import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("figs", exist_ok=True)
CLASSES = ["Normal", "DoS", "Fuzzy", "Imperson."]
res = pd.read_csv("multiclass_results.csv")
cms = pd.read_pickle("multiclass_cms.pkl")

def plot_cm(ax, cm, title):
    pct = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(CLASSES, rotation=20); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=10)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]:,}\n({pct[i, j]:.1%})", ha="center", va="center",
                    color="white" if pct[i, j] > 0.5 else "black", fontsize=8)

# ---- Fig 8: confusion matrices (best with ID vs best without ID/bytes) ----
best_full = res[res.features == "A_full"].sort_values("macro_f1", ascending=False).iloc[0]
best_ctx = res[res.features == "C_no_bus_timing"].sort_values("macro_f1", ascending=False).iloc[0]
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
plot_cm(axes[0], cms[("A_full", best_full.model)], f"A: full features ({best_full.model})")
plot_cm(axes[1], cms[("C_no_bus_timing", best_ctx.model)], f"C: no raw ID/bytes, no bus timing ({best_ctx.model})")
plt.tight_layout(); plt.savefig("figs/08_multiclass_confusion.png", dpi=150); plt.close()

# ---- Fig 9: macro-F1 by model and feature set ----
fig, ax = plt.subplots(figsize=(9, 4))
res.pivot(index="model", columns="features", values="macro_f1").plot.bar(ax=ax, rot=15)
ax.set_ylim(0.9, 1.005); ax.set_ylabel("Macro-F1"); ax.set_title("Multi-class macro-F1 by model and feature set")
plt.tight_layout(); plt.savefig("figs/09_multiclass_macro_f1.png", dpi=150); plt.close()

# ---- Fig 10: per-class F1 for the best model without raw ID/bytes ----
r = res[(res.features == "C_no_bus_timing") & (res.model == best_ctx.model)].iloc[0]
vals = [r.f1_normal, r.f1_dos, r.f1_fuzzy, r.f1_imp]
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.bar(CLASSES, vals, color=["tab:gray", "tab:red", "tab:orange", "tab:purple"])
ax.set_ylim(0.9, 1.005); ax.set_ylabel("F1"); ax.set_title(f"Per-class F1 - {best_ctx.model}, set C")
for i, v in enumerate(vals): ax.text(i, v + 0.001, f"{v:.3f}", ha="center")
plt.tight_layout(); plt.savefig("figs/10_per_class_f1.png", dpi=150); plt.close()

# ---- Fig 11: summary across the three binary experiments (best model per feature level) ----
def best_f1(path, mapping):
    d = pd.read_csv(path)
    return {lvl: d[d.features == name].f1.max() for lvl, name in mapping.items()}
summary = pd.DataFrame({
    "DoS":           best_f1("dos_results.csv",   {"Full": "1_full", "Context": "2_context", "Timing-only": "3_timing"}),
    "Fuzzy":         best_f1("fuzzy_results.csv", {"Full": "1_full", "Context": "2_context", "Timing-only": "4_timing_only"}),
    "Impersonation": best_f1("imp_results.csv",   {"Full": "1_full", "Context": "2_context", "Timing-only": "4_timing_only"}),
}).T
print("Best F1 per attack and feature level (binary experiments):\n", summary.round(3))
summary.to_csv("summary_across_attacks.csv")
ax = summary.plot.bar(figsize=(8, 4), rot=0)
ax.set_ylabel("Best F1 over models"); ax.set_ylim(0, 1.05)
ax.set_title("What information does each attack need to be detected?")
plt.tight_layout(); plt.savefig("figs/11_summary_across_attacks.png", dpi=150); plt.close()

print("\nMulti-class results (best per feature set):")
print(res.sort_values("macro_f1", ascending=False).groupby("features").head(1)[
    ["features", "model", "macro_f1", "acc", "f1_fuzzy", "f1_imp"]].to_string(index=False))
print("\nSaved figs 08-11")