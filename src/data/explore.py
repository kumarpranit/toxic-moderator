import pandas as pd
from datasets import load_from_disk
from pathlib import Path
import yaml

with open("config.yaml") as f:
    config = yaml.safe_load(f)

PROCESSED_DIR = Path(config["data"]["processed_dir"])
SPLITS_DIR = Path(config["data"]["splits_dir"])

def explore():
    print("=" * 60)
    print("LOADING BALANCED POOL")
    print("=" * 60)
    ds = load_from_disk(str(PROCESSED_DIR / "balanced_pool"))
    df = ds.to_pandas()

    print(f"\nTotal records : {len(df)}")
    print(f"Columns       : {list(df.columns)}")

    print("\n--- Class distribution ---")
    print(df.groupby(["category", "severity"]).size().to_string())

    print("\n--- Sources ---")
    print(df["source"].value_counts().to_string())

    print("\n--- Text length stats (words) ---")
    df["word_count"] = df["text"].apply(lambda x: len(str(x).split()))
    print(df["word_count"].describe().round(1).to_string())

    print("\n--- Duplicate IDs ---")
    print(f"Duplicate IDs : {df['id'].duplicated().sum()}")

    print("\n--- Missing values ---")
    print(df.isnull().sum().to_string())

    print("\n--- Empty or very short texts (< 3 words) ---")
    short = df[df["word_count"] < 3]
    print(f"Count : {len(short)}")
    if len(short) > 0:
        print(short[["text", "category", "severity"]].head(10).to_string())

    print("\n--- Sample records per category ---")
    for cat in df["category"].unique():
        print(f"\n[ {cat} ]")
        sample = df[df["category"] == cat].sample(3, random_state=42)
        for _, row in sample.iterrows():
            print(f"  severity={row['severity']} | {str(row['text'])[:120]}")

    print("\n--- Suspicious patterns ---")
    print(f"Texts with [URL]  : {df['text'].str.contains('[URL]', regex=False).sum()}")
    print(f"Texts with [USER] : {df['text'].str.contains('[USER]', regex=False).sum()}")
    print(f"Texts with http   : {df['text'].str.contains('http', regex=False).sum()}")
    print(f"All caps texts    : {df['text'].apply(lambda x: x.isupper()).sum()}")
    print(f"Very long (>100w) : {(df['word_count'] > 100).sum()}")
    print(f"Very short (<5w)  : {(df['word_count'] < 5).sum()}")

    print("\n" + "=" * 60)
    print("DONE — review above before proceeding to Phase 4")
    print("=" * 60)

if __name__ == "__main__":
    explore()
