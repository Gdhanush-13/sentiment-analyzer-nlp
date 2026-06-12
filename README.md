# Sentiment Analyzer NLP 🎭

A **bidirectional LSTM sentiment classifier** built from scratch using PyTorch.  
Trained on the IMDb movie reviews dataset. Achieves **~88–90% test accuracy**.

## What's Built from Scratch

| Component | Implementation |
|---|---|
| LSTM Cell | 4-gate equations (`i`, `f`, `g`, `o`) using only `nn.Linear` |
| Bidirectional LSTM | Forward + backward pass manually composed |
| Stacked BiLSTM | Multi-layer with input from previous layer |
| Custom Tokenizer | Word-level vocabulary builder with `<PAD>` / `<UNK>` |
| Training Loop | Adam + gradient clipping + LR scheduler |
| IMDb Loader | Direct download via `urllib`, raw file parsing |

## Model Architecture

```
Input (token ids)
  ↓
Embedding(vocab_size, 128)
  ↓
Bidirectional LSTM × 2 layers    [manual LSTMCell implementation]
  ↓
Max-over-time pooling
  ↓
Dropout(0.4)
  ↓
Linear(512 → 2)  →  Softmax
```

## Quick Start

```bash
pip install -r requirements.txt

# Train — downloads IMDb (~84 MB) automatically
python train.py

# Inference CLI
python inference.py "This film was absolutely brilliant!"
python inference.py --demo

# Serve FastAPI
uvicorn api.app:app --reload --port 8000
# Then open web/index.html in your browser
```

## Project Structure

```
sentiment-analyzer-nlp/
├── src/
│   ├── model.py        # LSTMCell + SentimentLSTM (from scratch)
│   ├── tokenizer.py    # Word-level Vocabulary builder
│   ├── dataset.py      # IMDb downloader + PyTorch Dataset
│   └── trainer.py      # Training loop with metrics
├── api/
│   └── app.py          # FastAPI prediction endpoint
├── web/
│   └── index.html      # Standalone UI (no build step)
├── train.py            # End-to-end training script
├── inference.py        # CLI inference
└── requirements.txt
```

## API

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Absolutely loved it!"}'
```

```json
{
  "text": "Absolutely loved it!",
  "sentiment": "POSITIVE",
  "confidence": 0.9741,
  "probabilities": { "NEGATIVE": 0.0259, "POSITIVE": 0.9741 }
}
```

## Training Output

```
Epoch  1/10  |  loss: 0.6231  acc: 64.80%  |  val_loss: 0.5412  val_acc: 72.36%
Epoch  5/10  |  loss: 0.3104  acc: 87.12%  |  val_loss: 0.2981  val_acc: 87.88%
Epoch 10/10  |  loss: 0.2187  acc: 91.44%  |  val_loss: 0.2842  val_acc: 89.12%

Test Accuracy : 88.74%
```

## Tech Stack

`Python 3.x` · `PyTorch` · `FastAPI` · `Vanilla HTML/CSS/JS`  
No pre-trained models. No Hugging Face. Pure from-scratch implementation.
