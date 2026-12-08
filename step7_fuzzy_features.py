import pandas as pd

from can_features import build_features


def main():
    frames = pd.read_csv("fuzzy_parsed.csv")
    features = build_features(frames, lag2=False, novelty=True)
    features.to_csv("fuzzy_features.csv", index=False)
    print(f"Saved fuzzy_features.csv with {len(features):,} frames")


if __name__ == "__main__":
    main()