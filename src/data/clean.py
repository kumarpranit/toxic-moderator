import pandas as pd
from datasets import load_from_disk, Dataset
from pathlib import Path
import re
import yaml

with open("config.yaml") as f:
    config = yaml.safe_load(f)

PROCESSED_DIR = Path(config["data"]["processed_dir"])

def clean_text(text: str) -> str:
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)
    text = text.strip()
    return text

def main():
    print("Loading balanced pool...")
    ds = load_from_disk(str(PROCESSED_DIR / "balanced_pool"))
    df = ds.to_pandas()
    print(f"  Before cleaning: {len(df)} records")

    # Fix 1 — clean whitespace and non-ASCII
    df["text"] = df["text"].apply(clean_text)

    # Fix 2 — remove all-caps (usually noise)
    all_caps = df["text"].apply(lambda x: x.isupper())
    df = df[~all_caps].reset_index(drop=True)
    print(f"  Removed {all_caps.sum()} all-caps records")

    # Fix 3 — reduce severely oversampled classes to real data only
    # threat_violence sev=2 has only 5 real examples — cap at 500
    mask = (df["category"] == "threat_violence") & (df["severity"] == 2)
    unique_texts = df[mask]["text"].unique()
    capped = df[mask].drop_duplicates(subset="text")
    capped = capped.sample(min(len(capped), 500), replace=True, random_state=42)
    df = pd.concat([df[~mask], capped]).reset_index(drop=True)
    print(f"  Capped threat_violence sev=2: {mask.sum()} → {len(capped)}")

    # Fix 4 — sexual_explicit — cap at real unique count x3
    for sev in [1, 2]:
        mask = (df["category"] == "sexual_explicit") & (df["severity"] == sev)
        unique_count = df[mask]["text"].nunique()
        target = min(unique_count * 3, 500)
        capped = df[mask].sample(target, replace=True, random_state=42)
        df = pd.concat([df[~mask], capped]).reset_index(drop=True)
        print(f"  Capped sexual_explicit sev={sev}: → {target}")

    print(f"\n  After cleaning: {len(df)} records")
    print("\nFinal distribution:")
    print(df.groupby(["category", "severity"]).size().to_string())

    ds_clean = Dataset.from_pandas(df, preserve_index=False)
    ds_clean.save_to_disk(str(PROCESSED_DIR / "balanced_pool"))
    print("\nSaved cleaned pool.")

if __name__ == "__main__":
    main()