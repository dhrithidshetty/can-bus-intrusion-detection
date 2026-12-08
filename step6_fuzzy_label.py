import pandas as pd

from can_features import FRAME_KEY, read_raw


def main():
    clean = read_raw("Attack_free_dataset.txt")
    fuzzy = read_raw("Fuzzy_attack_dataset.txt")

    cutoff = int(0.70 * len(clean))
    reference = clean.iloc[:cutoff][FRAME_KEY].drop_duplicates()
    distinct_per_id = reference.groupby("can_id").size()

    known_keys = pd.MultiIndex.from_frame(reference)
    fuzzy_keys = pd.MultiIndex.from_frame(fuzzy[FRAME_KEY])
    unknown_frame = ~fuzzy_keys.isin(known_keys)

    # This count is for offline labels. The model never receives it as a feature.
    frequency = fuzzy.groupby(FRAME_KEY, sort=False)["timestamp"].transform("size")
    static_id = fuzzy["can_id"].map(distinct_per_id).le(20)
    fuzzy["label"] = (static_id & unknown_frame & frequency.le(2)).astype("uint8")

    fuzzy.to_csv("fuzzy_parsed.csv", index=False)
    clean.to_csv("attackfree_parsed.csv", index=False)

    print(f"Fuzzy frames: {len(fuzzy):,}; heuristic positives: {int(fuzzy.label.sum()):,}")
    print(f"Clean reference frames: {cutoff:,}; reserved clean frames: {len(clean) - cutoff:,}")


if __name__ == "__main__":
    main()