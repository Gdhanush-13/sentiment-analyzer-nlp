import json
import os
import pickle
import sys

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import SentimentLSTM
from src.tokenizer import Vocabulary

app = FastAPI(title="Sentiment Analyzer API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")

_model:   SentimentLSTM | None = None
_vocab:   Vocabulary    | None = None
_max_len: int                  = 256
_device   = torch.device("cpu")

LABELS = ["NEGATIVE", "POSITIVE"]


def _load_once() -> None:
    global _model, _vocab, _max_len
    if _model is not None:
        return

    cfg_path   = os.path.join(MODEL_DIR, "config.json")
    vocab_path = os.path.join(MODEL_DIR, "vocab.pkl")
    model_path = os.path.join(MODEL_DIR, "sentiment_model.pt")

    if not all(os.path.exists(p) for p in [cfg_path, vocab_path, model_path]):
        raise RuntimeError(
            "Trained model not found. Run `python train.py` first."
        )

    with open(cfg_path) as f:
        cfg = json.load(f)
    with open(vocab_path, "rb") as f:
        _vocab = pickle.load(f)

    _max_len = cfg.pop("max_len", 256)
    _model = SentimentLSTM(**cfg)
    _model.load_state_dict(torch.load(model_path, map_location=_device))
    _model.eval()


@app.on_event("startup")
def startup():
    try:
        _load_once()
        print("Model loaded successfully.")
    except RuntimeError as e:
        print(f"Warning: {e}")


class PredictRequest(BaseModel):
    text: str


class PredictResponse(BaseModel):
    text: str
    sentiment: str
    confidence: float
    probabilities: dict


@app.get("/")
def root():
    return {"message": "Sentiment Analyzer API", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if not req.text.strip():
        raise HTTPException(400, "Text cannot be empty.")

    try:
        _load_once()
    except RuntimeError as e:
        raise HTTPException(503, str(e))

    ids = _vocab.encode(req.text, max_len=_max_len)
    ids = ids + [0] * (_max_len - len(ids))
    x   = torch.tensor([ids], dtype=torch.long, device=_device)

    with torch.no_grad():
        logits = _model(x)
        probs  = torch.softmax(logits, dim=-1)[0].tolist()

    pred = int(probs.index(max(probs)))

    return {
        "text":          req.text,
        "sentiment":     LABELS[pred],
        "confidence":    round(probs[pred], 4),
        "probabilities": {
            "NEGATIVE": round(probs[0], 4),
            "POSITIVE": round(probs[1], 4),
        },
    }
