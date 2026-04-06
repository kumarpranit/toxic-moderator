import yaml
from datasets import load_from_disk, DatasetDict
from pathlib import Path
from sklearn.model_selection import train_test_split
import pandas as pd

with open("config.yaml") as f:
    config = yaml.safe_load(f)

PROCESSED_DIR = Path(config["data"]["processed_dir"])
SPLITS_DIR = Path(config["data"]["splits_dir"])
SPLITS_DIR.mkdir(parents=True, exist_ok=True)

def main():
    print("Loading balanced pool...")
    ds = load_from_disk(str(PROCESSED_DIR / "balanced_pool"))
    df = ds.to_pandas()
    print(f"  Total records: {len(df)}")

    train_df, temp_df = train_test_split(
        df, test_size=0.30,
        stratify=df["category"],
        random_state=42
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50,
        stratify=temp_df["category"],
        random_state=42
    )

    print(f"\n  Train: {len(train_df)} records")
    print(f"  Val:   {len(val_df)} records")
    print(f"  Test:  {len(test_df)} records")

    dataset_dict = DatasetDict({
        "train": ds.from_pandas(train_df, preserve_index=False),
        "validation": ds.from_pandas(val_df, preserve_index=False),
        "test": ds.from_pandas(test_df, preserve_index=False),
    })

    dataset_dict.save_to_disk(str(SPLITS_DIR / "final_splits"))
    print(f"\nSaved splits to {SPLITS_DIR}/final_splits")

    print("\nTrain class distribution:")
    print(train_df["category"].value_counts().to_string())

if __name__ == "__main__":
    main()
