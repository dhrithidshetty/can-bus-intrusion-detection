from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from can_features import CONTEXT

CLASSES = [0, 1, 2, 3]
COUNTS = [2, 3, 5, 8, len(CONTEXT)]


def forest():
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=14,
        n_jobs=-1,
        random_state=42,
    )


def evaluate(model, frame, features, stage):
    scores = f1_score(
        frame["cls"],
        model.predict(frame[features]),
        labels=CLASSES,
        average=None,
        zero_division=0,
    )
    return {
        "stage": stage,
        "top_k": len(features),
        "macro_f1": scores.mean(),
        "f1_normal": scores[0],
        "f1_dos": scores[1],
        "f1_fuzzy": scores[2],
        "f1_imp": scores[3],
        "features": ", ".join(features),
    }


def main():
    data = pd.read_pickle("all_features.pkl")
    train_pool = data.loc[data.order.lt(0.50)]
    validation = data.loc[data.order.ge(0.50) & data.order.lt(0.70)]
    test = data.loc[data.order.ge(0.70)]

    for name, frame in [("train", train_pool), ("validation", validation), ("test", test)]:
        if set(frame["cls"]) != set(CLASSES):
            raise ValueError(f"The {name} split must contain all four classes.")

    train = pd.concat([
        group.sample(n=min(len(group), 40_000), random_state=42)
        for _, group in train_pool.groupby("cls")
    ])

    ranking_model = forest().fit(train[CONTEXT], train["cls"])
    ranking = pd.Series(ranking_model.feature_importances_, index=CONTEXT)
    ranked = ranking.sort_values(ascending=False, kind="stable").index.to_list()

    models = {}
    rows = []
    for k in COUNTS:
        columns = ranked[:k]
        model = forest().fit(train[columns], train["cls"])
        models[k] = model
        rows.append(evaluate(model, validation, columns, "validation"))

    best = max(row["macro_f1"] for row in rows)
    selected = min(row["top_k"] for row in rows if row["macro_f1"] >= best - 0.001)

    for k in sorted({selected, len(CONTEXT)}):
        rows.append(evaluate(models[k], test, ranked[:k], "test"))

    results = pd.DataFrame(rows)
    results["selected"] = results["top_k"].eq(selected)
    results.to_csv("feature_selection_results.csv", index=False, float_format="%.6f")

    print(results.drop(columns="features").to_string(index=False))
    print(f"Selected on validation: {selected} features")
    print(", ".join(ranked[:selected]))

    Path("figs").mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    val_rows = results.loc[results.stage.eq("validation")]
    test_rows = results.loc[results.stage.eq("test")]

    ax.plot(val_rows.top_k, val_rows.macro_f1, "o-", label="Validation")
    ax.scatter(test_rows.top_k, test_rows.macro_f1, marker="D", label="Final test")
    ax.set(xlabel="Feature count", ylabel="Macro-F1", xticks=COUNTS)
    ax.legend()
    fig.tight_layout()
    fig.savefig("figs/15_feature_selection.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()