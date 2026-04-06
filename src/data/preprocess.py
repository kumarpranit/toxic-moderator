import pandas as pd
import yaml
from datasets import load_dataset, Dataset, load_from_disk
from pathlib import Path
from collections import Counter
import hashlib

with open("config.yaml") as f:
    config = yaml.safe_load(f)

RAW_DIR = Path(config["data"]["raw_dir"])
PROCESSED_DIR = Path(config["data"]["processed_dir"])
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

def make_id(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]

def load_spam():
    print("Loading spam dataset...")
    ds = load_dataset("ucirvine/sms_spam", split="train")
    df = ds.to_pandas()
    records = []
    for _, row in df.iterrows():
        text = str(row["sms"]).strip()
        if len(text.split()) < 5:
            continue
        label = row["label"]
        if label == 1:
            category, severity = "spam_scam", 2
        else:
            category, severity = "clean", 0
        records.append({
            "id":           make_id(text),
            "text":         text,
            "source":       "sms_spam",
            "category":     category,
            "severity":     severity,
            "is_labeled":   True,
            "is_duplicate": False,
        })
    print(f"  Spam: {len(records)} records")
    return records

def normalize_text(text: str) -> str:
    import re
    text = re.sub(r"http\S+|www\S+", "[URL]", text)
    text = re.sub(r"@\w+", "[USER]", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def balance_classes(df: pd.DataFrame) -> pd.DataFrame:
    print("\nBalancing classes...")
    target_counts = {
        ("clean",            0): 15000,
        ("hate_speech",      1):  2000,
        ("hate_speech",      2):  2000,
        ("threat_violence",  1):  2000,
        ("threat_violence",  2):  2000,
        ("sexual_explicit",  1):  1000,
        ("sexual_explicit",  2):  1000,
        ("spam_scam",        2):  2000,
    }
    balanced = []
    for (cat, sev), target in target_counts.items():
        subset = df[(df["category"] == cat) & (df["severity"] == sev)]
        current = len(subset)
        if current == 0:
            print(f"  WARNING: no records for ({cat}, {sev})")
            continue
        if current >= target:
            sampled = subset.sample(n=target, random_state=42)
        else:
            sampled = subset.sample(n=target, replace=True, random_state=42)
            print(f"  Oversampled ({cat}, {sev}): {current} → {target}")
        balanced.append(sampled)
        print(f"  ({cat}, severity={sev}): {current} → {target}")
    return pd.concat(balanced).sample(frac=1, random_state=42).reset_index(drop=True)

def main():
    print("Loading raw pool...")
    raw_ds = load_from_disk(str(RAW_DIR / "raw_pool"))
    df = raw_ds.to_pandas()
    print(f"  Raw records: {len(df)}")

    spam_records = load_spam()
    spam_df = pd.DataFrame(spam_records)
    df = pd.concat([df, spam_df]).drop_duplicates(subset="id").reset_index(drop=True)
    print(f"  After adding spam: {len(df)} records")

    print("\nNormalizing text...")
    df["text"] = df["text"].apply(normalize_text)

    df = balance_classes(df)

    print(f"\nFinal dataset: {len(df)} records")
    print("\nFinal class distribution:")
    print(df.groupby(["category", "severity"]).size().to_string())

    ds = Dataset.from_pandas(df, preserve_index=False)
    ds.save_to_disk(str(PROCESSED_DIR / "balanced_pool"))
    print(f"\nSaved to {PROCESSED_DIR}/balanced_pool")

if __name__ == "__main__":
    main()
