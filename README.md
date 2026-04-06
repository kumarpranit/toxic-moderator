# Toxic Content Moderator

Real-time toxic content moderation system fine-tuned on DistilBERT.

## What it does
Classifies social media posts into 4 categories with severity scoring:
- Hate speech (mild / severe)
- Threat & violence (mild / severe)
- Sexual explicit content
- Spam & scam

## Results
| Category | F1 Score |
|----------|----------|
| Spam / scam | 0.96 |
| Clean content | 0.91 |
| Threat / violence | 0.78 |
| Hate speech | 0.67 |

Overall accuracy: 92% — Latency: ~68ms

## Stack
- Python 3.13
- PyTorch + HuggingFace Transformers
- DistilBERT (67M parameters)
- FastAPI inference server
- Apple M4 GPU (MPS)

## Setup
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run inference server
```bash
python3 src/models/serve.py
```

## API
```bash
curl -X POST http://localhost:8000/moderate \
  -H "Content-Type: application/json" \
  -d '{"text": "your post here", "user_id": "user123"}'
```

## Pipeline
1. Data collection — HuggingFace datasets
2. Cleaning & balancing — dedup, oversample, stratify
3. Tokenization — DistilBERT tokenizer, 128 tokens
4. Fine-tuning — 4 epochs, M4 GPU
5. Inference API — FastAPI, real-time
