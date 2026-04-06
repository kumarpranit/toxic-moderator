import torch
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from pathlib import Path
import yaml
import time
import uvicorn

with open("config.yaml") as f:
    config = yaml.safe_load(f)

MODEL_NAME  = config["model"]["base_model"]
MAX_LENGTH  = config["data"]["max_length"]
CHECKPOINTS = Path(config["training"]["output_dir"])

CATEGORY_MAP = {
    0: "clean",
    1: "hate_speech",
    2: "threat_violence",
    3: "sexual_explicit",
    4: "spam_scam",
}

SEVERITY_MAP = {0: "clean", 1: "mild", 2: "severe"}

THRESHOLDS = {
    "clean":            0.5,
    "hate_speech":      0.6,
    "threat_violence":  0.5,
    "sexual_explicit":  0.5,
    "spam_scam":        0.5,
}

ACTION_MAP = {
    "clean":            "allow",
    "hate_speech":      "flag_review",
    "threat_violence":  "auto_block",
    "sexual_explicit":  "flag_review",
    "spam_scam":        "auto_block",
}

app = FastAPI(title="Toxic Content Moderator", version="1.0")

class ModerationRequest(BaseModel):
    text: str
    user_id: str = "anonymous"

class ModerationResponse(BaseModel):
    text: str
    category: str
    severity: str
    confidence: float
    action: str
    scores: dict
    latency_ms: float
    flagged: bool

def load_model():
    global model, tokenizer, device
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    checkpoints = sorted(CHECKPOINTS.glob("checkpoint-*"))
    if not checkpoints:
        raise RuntimeError("No checkpoint found in outputs/checkpoints/")
    best = Path("outputs/checkpoints/checkpoint-1533")
    print(f"Loading checkpoint: {best}")

    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)
    model = DistilBertForSequenceClassification.from_pretrained(
        str(best), num_labels=5
    )
    model.to(device)
    model.eval()
    print("Model ready.")

def preprocess(text: str):
    import re
    text = re.sub(r"http\S+|www\S+", "[URL]", text)
    text = re.sub(r"@\w+", "[USER]", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def predict(text: str):
    cleaned = preprocess(text)
    inputs = tokenizer(
        cleaned,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
    )
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]

    scores = {CATEGORY_MAP[i]: round(float(p), 4) for i, p in enumerate(probs)}

    # Apply per-category thresholds
    category_idx = np.argmax(probs)
    category = CATEGORY_MAP[category_idx]
    confidence = float(probs[category_idx])

    if confidence < THRESHOLDS[category]:
        category = "clean"
        confidence = float(probs[0])

    severity = "severe" if confidence > 0.8 else "mild" if confidence > 0.5 else "clean"
    if category == "clean":
        severity = "clean"

    return category, severity, confidence, scores

@app.on_event("startup")
def startup():
    load_model()

@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME}

@app.post("/moderate", response_model=ModerationResponse)
def moderate(request: ModerationRequest):
    if not request.text or len(request.text.strip()) == 0:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    start = time.time()
    category, severity, confidence, scores = predict(request.text)
    latency_ms = round((time.time() - start) * 1000, 2)

    flagged = category != "clean"
    action = ACTION_MAP[category]

    return ModerationResponse(
        text=request.text[:100] + "..." if len(request.text) > 100 else request.text,
        category=category,
        severity=severity,
        confidence=round(confidence, 4),
        action=action,
        scores=scores,
        latency_ms=latency_ms,
        flagged=flagged,
    )

@app.post("/moderate/batch")
def moderate_batch(requests: list[ModerationRequest]):
    if len(requests) > 50:
        raise HTTPException(status_code=400, detail="Max batch size is 50")
    return [moderate(r) for r in requests]

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
