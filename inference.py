"""
inference.py — run sentiment prediction on custom text.

Usage:
    python inference.py "This movie was absolutely fantastic!"
    python inference.py --demo
"""

import argparse
import json
import os
import pickle
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.model import SentimentLSTM
from src.tokenizer import Vocabulary


LABELS = {0: "NEGATIVE 😞", 1: "POSITIVE 😊"}


def load_model(model_dir: str = "./models"):
    with open(f"{model_dir}/config.json") as f:
        cfg = json.load(f)
    with open(f"{model_dir}/vocab.pkl", "rb") as f:
        vocab: Vocabulary = pickle.load(f)

    model = SentimentLSTM(**{k: cfg[k] for k in cfg if k != "max_len"})
    model.load_state_dict(
        torch.load(f"{model_dir}/sentiment_model.pt", map_location="cpu")
    )
    model.eval()
    return model, vocab, cfg["max_len"]


def predict(text: str, model: SentimentLSTM, vocab: Vocabulary, max_len: int):
    ids  = vocab.encode(text, max_len=max_len)
    pad  = max_len - len(ids)
    ids  = ids + [0] * pad
    x    = torch.tensor([ids], dtype=torch.long)

    with torch.no_grad():
        logits = model(x)
        probs  = torch.softmax(logits, dim=-1)[0]
        pred   = probs.argmax().item()

    return pred, probs[pred].item()


def main() -> None:
    parser = argparse.ArgumentParser(description="Sentiment Predictor")
    parser.add_argument("text", nargs="?", default=None,
                        help="Text to analyse")
    parser.add_argument("--demo", action="store_true",
                        help="Run on a few demo sentences")
    args = parser.parse_args()

    model, vocab, max_len = load_model()

    if args.demo:
        demos = [
            "This film was an absolute masterpiece. Loved every second.",
            "Terrible plot, bad acting, waste of time.",
            "Not bad but not great either. Some good moments.",
            "One of the best movies I have ever seen in my life!",
            "I couldn't even finish it. So boring and predictable.",
        ]
        print("\n── Demo Predictions ──────────────────────────")
        for text in demos:
            pred, conf = predict(text, model, vocab, max_len)
            print(f"  [{LABELS[pred]} ({conf*100:.1f}%)]")
            print(f"  {text[:80]}\n")
    elif args.text:
        pred, conf = predict(args.text, model, vocab, max_len)
        print(f"\n  Sentiment : {LABELS[pred]}")
        print(f"  Confidence: {conf * 100:.1f}%")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
