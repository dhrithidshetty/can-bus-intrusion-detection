import pandas as pd

# ---- change this to where your file is ----
PATH = "DoS_attack_dataset.txt"
OUT  = "dos_parsed.csv"

# Each line: Timestamp: 0.000000  ID: 0316  000  DLC: 8  05 20 ea 0a 20 1a 00 7f
cols = ["ts_label", "timestamp", "id_label", "can_id", "zero", "dlc_label", "dlc"] \
       + [f"d{i}" for i in range(8)]

df = pd.read_csv(PATH, sep=r"\s+", header=None, names=cols, dtype=str)
df = df.drop(columns=["ts_label", "id_label", "dlc_label", "zero"])

# Convert types
df["timestamp"] = df["timestamp"].astype(float)
df["dlc"] = df["dlc"].astype(int)
df["can_id"] = df["can_id"].apply(lambda x: int(x, 16))      # hex -> int
for i in range(8):
    # messages with DLC < 8 have missing bytes -> pad with 00
    df[f"d{i}"] = df[f"d{i}"].fillna("00").apply(lambda x: int(x, 16))

# DoS label: injected messages use ID 0x000 (highest priority on the bus)
df["label"] = (df["can_id"] == 0).astype(int)

print(df.head(), "\n")
print("Shape:", df.shape)
print(df["label"].value_counts(), "\n")
print(df["dlc"].value_counts())

df.to_csv(OUT, index=False)
print(f"\nSaved to {OUT}")