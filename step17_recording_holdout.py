from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score
from sklearn.tree import DecisionTreeClassifier

from can_features import ATTACKS, CONTEXT, RAW, build_features

TARGET_FPR = 0.01
STRICT = "Target recording excluded"
RELAXED = "Target normal frames included"


def sample(frame, limit):
    return frame.sample(n=min(limit, len(frame)), random_state=42)


def fit_data(train, target, include_target_normal):
    other_sources = train.loc[train.source.ne(target)]

    normal_pool = train if include_target_normal else other_sources
    normal_groups = normal_pool.loc[normal_pool.cls.eq(0)].groupby("source")
    budget = 18_000 // normal_groups.ngroups
    normal = pd.concat([sample(group, budget) for _, group in normal_groups])

    positives = other_sources.loc[other_sources.cls.ne(0)]
    attacks = pd.concat([
        sample(group, 40_000)
        for _, group in positives.groupby("cls")
    ])
    return pd.concat([normal, attacks], ignore_index=True)


def measure(model, threshold, frame, target, protocol, model_name, test_set):
    truth = frame["cls"].ne(0).to_numpy()
    scores = model.predict_proba(frame[CONTEXT])[:, 1]
    alerts = scores > threshold

    tp = int((alerts & truth).sum())
    fp = int((alerts & ~truth).sum())
    positives = int(truth.sum())
    negatives = len(truth) - positives
    minutes = (frame["timestamp"].max() - frame["timestamp"].min()) / 60

    return {
        "held_out_attack": target,
        "protocol": protocol,
        "model": model_name,
        "test_set": test_set,
        "threshold": threshold,
        "frames": len(frame),
        "positives": positives,
        "true_positives": tp,
        "false_positives": fp,
        "recall": tp / positives if positives else np.nan,
        "fpr": fp / negatives if negatives else np.nan,
        "f1": f1_score(truth, alerts, zero_division=0) if positives else np.nan,
        "average_precision": (
            average_precision_score(truth, scores) if positives and negatives else np.nan
        ),
        "false_positive_frames_per_min": fp / minutes if minutes > 0 else np.nan,
    }


def main():
    columns = ["timestamp", "cls", "source", "order", *CONTEXT]
    data = pd.read_pickle("all_features.pkl")[columns]
    train = data.loc[data.order.lt(0.50)]
    val = data.loc[data.order.ge(0.50) & data.order.lt(0.70)]
    test = data.loc[data.order.ge(0.70)]

    clean_raw = pd.read_csv("attackfree_parsed.csv", usecols=RAW)
    clean_raw = clean_raw.sort_values("timestamp", kind="stable", ignore_index=True)
    clean_start = int(0.70 * len(clean_raw))

    # Reset feature state at the start of the reserved clean segment.
    clean = build_features(clean_raw.iloc[clean_start:])[["timestamp", *CONTEXT]].copy()
    clean["cls"] = 0

    makers = {
        "Decision stump": lambda: DecisionTreeClassifier(
            max_depth=1,
            random_state=42,
        ),
        "Random forest": lambda: RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            n_jobs=-1,
            random_state=42,
        ),
    }

    rows = []
    for target in ATTACKS:
        target_test = test.loc[test.source.eq(target)]
        calibration = val.loc[val.source.ne(target) & val.cls.eq(0), CONTEXT]

        if calibration.empty or target_test["cls"].eq(0).nunique() != 2:
            raise ValueError(f"Insufficient calibration or test data for {target}.")

        for protocol in (STRICT, RELAXED):
            training = fit_data(train, target, include_target_normal=protocol == RELAXED)

            for name, make_model in makers.items():
                model = make_model().fit(training[CONTEXT], training["cls"].ne(0))
                val_scores = model.predict_proba(calibration)[:, 1]
                threshold = np.quantile(val_scores, 1 - TARGET_FPR, method="higher")

                for test_set, frame in [("target_test", target_test), ("clean_test", clean)]:
                    rows.append(
                        measure(model, threshold, frame, target, protocol, name, test_set)
                    )

                print(f"Finished {target} | {protocol} | {name}", flush=True)

    results = pd.DataFrame(rows)
    results.to_csv("recording_holdout_results.csv", index=False, float_format="%.6f")

    target_rows = results.loc[results.test_set.eq("target_test")]
    print(target_rows[[
        "held_out_attack",
        "protocol",
        "model",
        "recall",
        "fpr",
        "f1",
        "average_precision",
    ]].to_string(index=False))

    Path("figs").mkdir(exist_ok=True)
    plot_rows = target_rows.loc[target_rows.model.eq("Random forest")]
    recall = plot_rows.pivot(
        index="held_out_attack",
        columns="protocol",
        values="recall",
    )
    ax = recall[[STRICT, RELAXED]].plot.bar(figsize=(8, 4), rot=0)
    ax.set(xlabel="Held-out attack", ylabel="Recall on target recording", ylim=(0, 1.05))
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig("figs/16_recording_holdout.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()