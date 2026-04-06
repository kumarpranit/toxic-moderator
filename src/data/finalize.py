import pandas as pd
from datasets import load_from_disk, Dataset, DatasetDict
from pathlib import Path
from sklearn.model_selection import train_test_split
import yaml

with open("config.yaml") as f:
    config = yaml.safe_load(f)

PROCESSED_DIR = Path(config["data"]["processed_dir"])
SPLITS_DIR = Path(config["data"]["splits_dir"])
SPLITS_DIR.mkdir(parents=True, exist_ok=True)

def main():
    print("Loading pool...")
    ds = load_from_disk(str(PROCESSED_DIR / "balanced_pool"))
    df = ds.to_pandas()

    # Merge sexual_explicit sev 1+2 into single label
    mask_sex = df["category"] == "sexual_explicit"
    df.loc[mask_sex, "severity"] = 1
    print("  Merged sexual_explicit sev=2 into sev=1")

    # Drop threat_violence sev=2 — only 5 real examples
    mask_tv2 = (df["category"] == "threat_violence") & (df["severity"] == 2)
    df = df[~mask_tv2].reset_index(drop=True)
    print(f"  Dropped threat_violence sev=2 ({mask_tv2.sum()} rows)")

    # Create combined label for stratification
    df["label"] = df["category"] + "_" + df["severity"].astype(str)

    print(f"\nFinal records: {len(df)}")
    print("\nFinal distribution:")
    print(df.groupby(["category", "severity"]).size().to_string())

    # Stratified splits
    train_df, temp_df = train_test_split(
        df, test_size=0.30,
        stratify=df["label"],
        random_state=42
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50,
        stratify=temp_df["label"],
        random_state=42
    )

    print(f"\nTrain : {len(train_df)}")
    print(f"Val   : {len(val_df)}")
    print(f"Test  : {len(test_df)}")

    dataset_dict = DatasetDict({
        "train":      Dataset.from_pandas(train_df, preserve_index=False),
        "validation": Dataset.from_pandas(val_df,   preserve_index=False),
        "test":       Dataset.from_pandas(test_df,  preserve_index=False),
    })

    dataset_dict.save_to_disk(str(SPLITS_DIR / "final_splits"))
    print(f"\nSaved final splits to {SPLITS_DIR}/final_splits")

if __name__ == "__main__":
    main()