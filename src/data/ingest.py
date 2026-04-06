import pandas as pd
from datasets import load_dataset, Dataset
from pathlib import Path
import hashlib
import yaml

with open("config.yaml") as f:
    config = yaml.safe_load(f)

RAW_DIR = Path(config["data"]["raw_dir"])
RAW_DIR.mkdir(parents=True, exist_ok=True)

def make_id(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]

def load_hate_speech():
    print("Loading hate speech offensive...")
    ds = load_dataset("tdavidson/hate_speech_offensive", split="train")
    df = ds.to_pandas()
    records = []
    for _, row in df.iterrows():
        text = str(row["tweet"]).strip()
        if len(text.split()) < 5:
            continue
        label = row["class"]
        if label == 0:
            category, severity = "hate_speech", 2
        elif label == 1:
            category, severity = "threat_violence", 1
        else:
            category, severity = "clean", 0
        records.append({
            "id":           make_id(text),
            "text":         text,
            "source":       "hate_speech_offensive",
            "category":     category,
            "severity":     severity,
            "is_labeled":   True,
            "is_duplicate": False,
        })
    print(f"  Hate speech: {len(records)} records")
    return records

def load_civil_comments():
    print("Loading Civil Comments...")
    ds = load_dataset("google/civil_comments", split="train[:20000]")
    df = ds.to_pandas()
    records = []
    for _, row in df.iterrows():
        text = str(row["text"]).strip()
        if len(text.split()) < 5:
            continue
        toxicity = float(row.get("toxicity", 0))
        threat = float(row.get("threat", 0))
        obscene = float(row.get("obscene", 0))
        if threat >= 0.5:
            category, severity = "threat_violence", 2 if threat >= 0.8 else 1
        elif obscene >= 0.5:
            category, severity = "sexual_explicit", 2 if obscene >= 0.8 else 1
        elif toxicity >= 0.5:
            category, severity = "hate_speech", 2 if toxicity >= 0.8 else 1
        else:
            category, severity = "clean", 0
        records.append({
            "id":           make_id(text),
            "text":         text,
            "source":       "civil_comments",
            "category":     category,
            "severity":     severity,
            "is_labeled":   True,
            "is_duplicate": False,
        })
    print(f"  Civil Comments: {len(records)} records")
    return records

def deduplicate(records):
    seen = set()
    unique = []
    for r in records:
        if r["id"] not in seen:
            seen.add(r["id"])
            unique.append(r)
        else:
            r["is_duplicate"] = True
    print(f"  After dedup: {len(unique)} unique records")
    return unique

def main():
    records = load_hate_speech() + load_civil_comments()
    records = deduplicate(records)
    df = pd.DataFrame(records)
    print("\nClass distribution:")
    print(df.groupby(["category", "severity"]).size().to_string())
    ds = Dataset.from_pandas(df, preserve_index=False)
    ds.save_to_disk(str(RAW_DIR / "raw_pool"))
    print(f"\nSaved to {RAW_DIR}/raw_pool")

if __name__ == "__main__":
    main()
