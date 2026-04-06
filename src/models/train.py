import yaml
import torch
import numpy as np
from pathlib import Path
from datasets import load_from_disk
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    TrainingArguments,
    Trainer,
)
from torch import nn
from sklearn.metrics import classification_report
import pandas as pd

with open("config.yaml") as f:
    config = yaml.safe_load(f)

SPLITS_DIR  = Path(config["data"]["splits_dir"])
OUTPUT_DIR  = Path(config["training"]["output_dir"])
MODEL_NAME  = config["model"]["base_model"]
NUM_EPOCHS  = config["training"]["num_epochs"]
BATCH_SIZE  = config["training"]["batch_size"]
LR          = float(config["training"]["learning_rate"])
WEIGHT_DECAY= config["training"]["weight_decay"]
WARMUP      = config["training"]["warmup_steps"]
DROPOUT     = config["model"]["dropout"]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CATEGORY_MAP = {
    0: "clean",
    1: "hate_speech",
    2: "threat_violence",
    3: "sexual_explicit",
    4: "spam_scam",
}
SEVERITY_MAP = {0: "clean", 1: "mild", 2: "severe"}

NUM_CATEGORIES = 5
NUM_SEVERITIES = 3

# ── Hierarchical model ──────────────────────────────────────────
class HierarchicalDistilBert(nn.Module):
    def __init__(self, model_name, num_categories, num_severities, dropout):
        super().__init__()
        self.distilbert = DistilBertForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_categories,
            seq_classif_dropout=dropout,
        )
        hidden_size = self.distilbert.config.dim

        # Severity head sits on top of DistilBERT's pooled output
        self.severity_head = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_severities),
        )

    def forward(self, input_ids, attention_mask,
                category_label=None, severity_label=None):

        outputs = self.distilbert.distilbert(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        # [CLS] token representation
        cls_output = outputs.last_hidden_state[:, 0, :]

        category_logits = self.distilbert.classifier(
            self.distilbert.pre_classifier(cls_output).clamp(min=0)
        )
        severity_logits = self.severity_head(cls_output)

        loss = None
        if category_label is not None and severity_label is not None:
            ce = nn.CrossEntropyLoss()
            cat_loss = ce(category_logits, category_label)
            sev_loss = ce(severity_logits, severity_label)
            loss = cat_loss + 0.5 * sev_loss

        return {
            "loss":              loss,
            "category_logits":   category_logits,
            "severity_logits":   severity_logits,
        }

# ── Custom Trainer ───────────────────────────────────────────────
class HierarchicalTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        loss = outputs["loss"]
        return (loss, outputs) if return_outputs else loss

# ── Metrics ──────────────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred

    if isinstance(logits, tuple):
        cat_logits, sev_logits = logits[0], logits[1]
    else:
        cat_logits = logits
        sev_logits = None

    cat_labels = labels[0] if isinstance(labels, tuple) else labels[:, 0]
    sev_labels = labels[1] if isinstance(labels, tuple) else labels[:, 1]

    cat_preds = np.argmax(cat_logits, axis=1)

    cat_acc = (cat_preds == cat_labels).mean()

    metrics = {"category_accuracy": float(cat_acc)}

    if sev_logits is not None:
        sev_preds = np.argmax(sev_logits, axis=1)
        sev_acc = (sev_preds == sev_labels).mean()
        metrics["severity_accuracy"] = float(sev_acc)

    return metrics

# ── Data collator ─────────────────────────────────────────────────
def collate_fn(batch):
    input_ids      = torch.stack([b["input_ids"]      for b in batch])
    attention_mask = torch.stack([b["attention_mask"]  for b in batch])
    category_label = torch.tensor([b["category_label"] for b in batch])
    severity_label = torch.tensor([b["severity_label"] for b in batch])
    return {
        "input_ids":       input_ids,
        "attention_mask":  attention_mask,
        "category_label":  category_label,
        "severity_label":  severity_label,
    }

# ── Main ──────────────────────────────────────────────────────────
def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    print("Loading tokenized splits...")
    splits = load_from_disk(str(SPLITS_DIR / "tokenized"))
    splits.set_format("torch")
    print(f"  Train : {len(splits['train'])}")
    print(f"  Val   : {len(splits['validation'])}")
    print(f"  Test  : {len(splits['test'])}")

    print(f"\nLoading model: {MODEL_NAME}")
    model = HierarchicalDistilBert(
        MODEL_NAME, NUM_CATEGORIES, NUM_SEVERITIES, DROPOUT
    )
    model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")

    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LR,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=WARMUP,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="category_accuracy",
        logging_steps=50,
        fp16=False,
        report_to="none",
    )

    trainer = HierarchicalTrainer(
        model=model,
        args=training_args,
        train_dataset=splits["train"],
        eval_dataset=splits["validation"],
        data_collator=collate_fn,
        compute_metrics=compute_metrics,
    )

    print("\nStarting training...")
    trainer.train()

    print("\nEvaluating on test set...")
    test_results = trainer.predict(splits["test"])
    cat_logits = test_results.predictions[0]
    sev_logits = test_results.predictions[1]
    cat_preds  = np.argmax(cat_logits, axis=1)
    cat_labels = test_results.label_ids[:, 0]

    print("\n=== CATEGORY CLASSIFICATION REPORT ===")
    print(classification_report(
        cat_labels, cat_preds,
        target_names=list(CATEGORY_MAP.values())
    ))

    model_save_path = OUTPUT_DIR / "best_model"
    model_save_path.mkdir(exist_ok=True)
    torch.save(model.state_dict(), model_save_path / "model.pt")
    print(f"\nModel saved to {model_save_path}")
    print("\nPhase 5 complete!")

if __name__ == "__main__":
    main()
