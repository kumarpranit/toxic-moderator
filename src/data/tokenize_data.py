import yaml
from datasets import load_from_disk, DatasetDict
from transformers import DistilBertTokenizerFast
from pathlib import Path

with open("config.yaml") as f:
    config = yaml.safe_load(f)

SPLITS_DIR   = Path(config["data"]["splits_dir"])
MODEL_NAME   = config["model"]["base_model"]
MAX_LENGTH   = config["data"]["max_length"]

CATEGORY_MAP = {
    "clean":            0,
    "hate_speech":      1,
    "threat_violence":  2,
    "sexual_explicit":  3,
    "spam_scam":        4,
}

SEVERITY_MAP = {0: 0, 1: 1, 2: 2}

def tokenize_and_label(batch):
    tokens = tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
    )
    tokens["category_label"] = [CATEGORY_MAP[c] for c in batch["category"]]
    tokens["severity_label"]  = [SEVERITY_MAP[s] for s in batch["severity"]]
    return tokens

def main():
    global tokenizer
    print(f"Loading tokenizer: {MODEL_NAME}")
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)

    print("Loading splits...")
    splits = load_from_disk(str(SPLITS_DIR / "final_splits"))
    print(f"  Train : {len(splits['train'])}")
    print(f"  Val   : {len(splits['validation'])}")
    print(f"  Test  : {len(splits['test'])}")

    print("\nTokenizing...")
    remove_cols = ["id", "text", "source", "category", "severity",
                   "is_labeled", "is_duplicate", "word_count", "label"]
    remove_cols = [c for c in remove_cols if c in splits["train"].column_names]

    tokenized = splits.map(
        tokenize_and_label,
        batched=True,
        batch_size=512,
        remove_columns=remove_cols,
        desc="Tokenizing"
    )

    tokenized.set_format("torch")

    print("\nSample tokenized record:")
    sample = tokenized["train"][0]
    print(f"  input_ids shape      : {sample['input_ids'].shape}")
    print(f"  attention_mask shape : {sample['attention_mask'].shape}")
    print(f"  category_label       : {sample['category_label']} "
          f"({list(CATEGORY_MAP.keys())[sample['category_label']]})")
    print(f"  severity_label       : {sample['severity_label']}")

    print("\nLabel distribution in train:")
    import pandas as pd
    labels = [tokenized["train"][i]["category_label"].item()
              for i in range(len(tokenized["train"]))]
    inv_map = {v: k for k, v in CATEGORY_MAP.items()}
    dist = pd.Series(labels).map(inv_map).value_counts()
    print(dist.to_string())

    save_path = SPLITS_DIR / "tokenized"
    tokenized.save_to_disk(str(save_path))
    print(f"\nSaved tokenized dataset to {save_path}")
    print("\nPhase 4 complete - ready for fine-tuning")

if __name__ == "__main__":
    main()
