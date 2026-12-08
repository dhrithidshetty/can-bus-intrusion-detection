import numpy as np

from can_features import BYTES, build_features, read_raw


def main():
    frames = read_raw("Impersonation_attack_dataset.txt")
    frames["timestamp"] -= frames["timestamp"].iloc[0]

    matches_payload = (frames[BYTES].to_numpy() == np.arange(1, 9)).all(axis=1)
    frames["label"] = (
        frames["can_id"].eq(0x164)
        & frames["dlc"].eq(8)
        & matches_payload
    ).astype("uint8")

    features = build_features(frames)
    features.to_csv("imp_features.csv", index=False)

    print(f"Saved imp_features.csv with {len(features):,} frames")
    print(f"Heuristic positives: {int(features.label.sum()):,}")


if __name__ == "__main__":
    main()