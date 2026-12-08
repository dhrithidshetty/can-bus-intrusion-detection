import numpy as np
import pandas as pd

from can_features import ATTACKS, RAW, build_features


def main():
    inputs = {
        "dos": "dos_parsed.csv",
        "fuzzy": "fuzzy_parsed.csv",
        "imp": "imp_features.csv",
    }

    recordings = []
    for source, path in inputs.items():
        frames = pd.read_csv(path, usecols=RAW + ["label"])
        features = build_features(frames)

        features["cls"] = np.where(features.pop("label").eq(1), ATTACKS[source], 0)
        features["source"] = source
        features["order"] = np.arange(len(features)) / len(features)

        recordings.append(features)
        print(f"{source}: {features.cls.value_counts().sort_index().to_dict()}")

    combined = pd.concat(recordings, ignore_index=True)
    combined.to_pickle("all_features.pkl")
    print(f"Saved all_features.pkl with {len(combined):,} frames")


if __name__ == "__main__":
    main()