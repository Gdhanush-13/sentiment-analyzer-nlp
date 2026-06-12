import os
import sys
import json
import pickle

import torch
from torch.utils.data import DataLoader, random_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.dataset import IMDbDataset, load_imdb
from src.model import SentimentLSTM
from src.tokenizer import Vocabulary
from src.trainer import Trainer


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 62)
    print("  Sentiment Analyzer — Bi-LSTM from Scratch on IMDb")
    print(f"  Device: {device}")
    print("=" * 62)

    # ── 1. Data ───────────────────────────────────────────────
    print("\n[1/4] Loading IMDb dataset …")
    (train_texts, train_labels), (test_texts, test_labels) = load_imdb("./data")
    print(f"   Train: {len(train_texts)}  |  Test: {len(test_texts)}")

    # ── 2. Vocabulary ─────────────────────────────────────────
    print("\n[2/4] Building vocabulary …")
    vocab = Vocabulary()
    vocab.build(train_texts, min_freq=2, max_size=25_000)
    print(f"   Vocab size: {len(vocab)}")

    os.makedirs("./models", exist_ok=True)
    with open("./models/vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)

    # ── 3. Datasets & Loaders ─────────────────────────────────
    MAX_LEN    = 256
    BATCH_SIZE = 64

    full_train = IMDbDataset(train_texts, train_labels, vocab, MAX_LEN)
    val_size   = int(0.1 * len(full_train))
    train_ds, val_ds = random_split(
        full_train, [len(full_train) - val_size, val_size]
    )
    test_ds = IMDbDataset(test_texts, test_labels, vocab, MAX_LEN)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ── 4. Model ──────────────────────────────────────────────
    print("\n[3/4] Building model …")
    model = SentimentLSTM(
        vocab_size=len(vocab),
        embed_dim=128,
        hidden_size=256,
        num_layers=2,
        num_classes=2,
        dropout=0.4,
    )
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Trainable parameters: {params:,}")

    # ── 5. Train ──────────────────────────────────────────────
    print("\n[4/4] Training (10 epochs) …\n")
    trainer = Trainer(model, device, lr=1e-3)
    history = trainer.fit(train_loader, val_loader, epochs=10)

    # ── 6. Test ───────────────────────────────────────────────
    test_loss, test_acc = trainer.evaluate(test_loader)
    print(f"\n   Test Loss     : {test_loss:.4f}")
    print(f"   Test Accuracy : {test_acc * 100:.2f}%")

    # ── 7. Save ───────────────────────────────────────────────
    torch.save(model.state_dict(), "./models/sentiment_model.pt")
    with open("./models/training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    # ── 8. Save config ────────────────────────────────────────
    config = {
        "vocab_size":  len(vocab),
        "embed_dim":   128,
        "hidden_size": 256,
        "num_layers":  2,
        "num_classes": 2,
        "dropout":     0.4,
        "max_len":     MAX_LEN,
    }
    with open("./models/config.json", "w") as f:
        json.dump(config, f, indent=2)

    print("\n" + "=" * 62)
    print(f"   Done!  Test Accuracy: {test_acc * 100:.2f}%")
    print("   Saved: ./models/sentiment_model.pt")
    print("=" * 62)


if __name__ == "__main__":
    main()
