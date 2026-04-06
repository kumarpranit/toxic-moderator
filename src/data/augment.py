
import pandas as pd
from datasets import load_from_disk, load_dataset, Dataset
from pathlib import Path
import hashlib
import yaml

with open("config.yaml") as f:
    config = yaml.safe_load(f)

PROCESSED_DIR = Path(config["data"]["processed_dir"])

def make_id(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]

def load_offcomeval():
    print("Loading OffComEval (sexual + threat content)...")
    ds = load_dataset("strombergnlp/offcomeval2020", split="train")
    df = ds.to_pandas()
    records = []
    for _, row in df.iterrows():
        text = str(row.get("text", "")).strip()
        if len(text.split()) < 5:
            continue
        is_sexual = row.get("is_explicit", 0)
        is_threat = row.get("is_threatening", 0)
        if is_threat == 1:
            category, severity = "threat_violence", 2
        elif is_sexual == 1:
            category, severity = "sexual_explicit", 2
        else:
            continue
        records.append({
            "id":           make_id(text),
            "text":         text,
            "source":       "offcomeval",
            "category":     category,
            "severity":     severity,
            "is_labeled":   True,
            "is_duplicate": False,
        })
    print(f"  OffComEval: {len(records)} records")
    return records

def load_solid():
    print("Loading SOLID (offensive tweets)...")
    ds = load_dataset("strombergnlp/solid", split="train[:10000]")
    df = ds.to_pandas()
    records = []
    for _, row in df.iterrows():
        text = str(row.get("text", "")).strip()
        if len(text.split()) < 5:
            continue
        label = row.get("subtask_a", "NOT")
        if label == "OFF":
            category, severity = "threat_violence", 2
        else:
            continue
        records.append({
            "id":           make_id(text),
            "text":         text,
            "source":       "solid",
            "category":     category,
            "severity":     severity,
            "is_labeled":   True,
            "is_duplicate": False,
        })
    print(f"  SOLID: {len(records)} records")
    return records

def main():
    print("Loading current pool...")
    ds = load_from_disk(str(PROCESSED_DIR / "balanced_pool"))
    df = ds.to_pandas()
    print(f"  Current records: {len(df)}")

    new_records = []
    try:
        new_records += load_offcomeval()
    except Exception as e:
        print(f"  OffComEval failed: {e}")
    try:
        new_records += load_solid()
    except Exception as e:
        print(f"  SOLID failed: {e}")

    if new_records:
        new_df = pd.DataFrame(new_records)
        df = pd.concat([df, new_df]).drop_duplicates(subset="id").reset_index(drop=True)
        print(f"  After augment: {len(df)} records")

    print("\nFinal distribution:")
    print(df.groupby(["category", "severity"]).size().to_string())

    ds_out = Dataset.from_pandas(df, preserve_index=False)
    ds_out.save_to_disk(str(PROCESSED_DIR / "balanced_pool"))
    print("\nSaved augmented pool.")

if __name__ == "__main__":
    main()
