import pandas as pd

from can_features import build_features


def main():
    frames = pd.read_csv("dos_parsed.csv")
    features = build_features(frames, payload=False, lag2=False)
    features.to_csv("dos_features.csv", index=False)
    print(f"Saved dos_features.csv with {len(features):,} frames")


if __name__ == "__main__":
    main()