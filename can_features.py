import numpy as np
import pandas as pd

BYTES = [f"d{i}" for i in range(8)]
RAW = ["timestamp", "can_id", "dlc", *BYTES]
FRAME_KEY = ["can_id", "dlc", *BYTES]
BUS_TIMING = ["dt_prev", "win_mean_dt", "win_std_dt"]
PER_ID = ["dlc", "dt_same_id", "bytes_changed", "bytes_changed_lag2", "id_count_win"]
PAYLOAD = ["payload_entropy", "n_unique_bytes", "byte_mean", "byte_std", "n_zero_bytes"]
CONTEXT = BUS_TIMING + PER_ID + PAYLOAD
ATTACKS = {"dos": 1, "fuzzy": 2, "imp": 3}


def read_raw(path):
    names = [
        "ts_tag", "timestamp", "id_tag", "can_id", "flags", "dlc_tag", "dlc",
        *BYTES, "extra",
    ]
    frames = pd.read_csv(path, sep=r"\s+", names=names, header=None, dtype=str)
    frames = frames.loc[:, RAW].copy()
    frames["timestamp"] = frames["timestamp"].astype(float)
    frames["can_id"] = frames["can_id"].map(lambda value: int(value, 16))
    frames["dlc"] = frames["dlc"].astype("uint8")
    for col in BYTES:
        frames[col] = (
            frames[col].fillna("00").map(lambda value: int(value, 16)).astype("uint8")
        )
    return frames.sort_values("timestamp", kind="stable", ignore_index=True)


def build_features(frames, *, payload=True, lag2=True, novelty=False):
    d = frames.sort_values("timestamp", kind="stable", ignore_index=True)
    window = 100
    group = d.groupby("can_id", sort=False)
    d["dt_prev"] = d["timestamp"].diff().fillna(0)
    d["dt_same_id"] = group["timestamp"].diff().fillna(0)

    current = d[BYTES].to_numpy()
    for lag, name in [(1, "bytes_changed"), (2, "bytes_changed_lag2")]:
        if lag == 2 and not lag2:
            break
        previous = group[BYTES].shift(lag).to_numpy()
        changed = (current != previous).sum(axis=1)
        changed[np.isnan(previous[:, 0])] = 0
        d[name] = changed.astype("uint8")

    counts = np.zeros(len(d), dtype="uint8")
    for positions in group.indices.values():
        left = np.searchsorted(positions, positions - window, side="right")
        counts[positions] = np.arange(1, len(positions) + 1) - left
    d["id_count_win"] = counts

    rolling = d["dt_prev"].rolling(window, min_periods=1)
    d["win_mean_dt"] = rolling.mean()
    d["win_std_dt"] = rolling.std().fillna(0)

    if payload:
        entropy = np.empty(len(d))
        unique = np.empty(len(d))
        for start in range(0, len(d), 100_000):
            end = min(start + 100_000, len(d))
            values = current[start:end]
            counts = (values[:, :, None] == values[:, None, :]).sum(axis=2)
            entropy[start:end] = (np.log2(8 / counts) / 8).sum(axis=1)
            unique[start:end] = (1.0 / counts).sum(axis=1)
        d["payload_entropy"] = entropy
        d["n_unique_bytes"] = unique
        d["byte_mean"] = current.mean(axis=1)
        d["byte_std"] = current.std(axis=1)
        d["n_zero_bytes"] = (current == 0).sum(axis=1).astype("uint8")

    if novelty:
        d["payload_seen_before"] = d.duplicated(FRAME_KEY).astype("uint8")

    return d