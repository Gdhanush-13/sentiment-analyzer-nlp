import os
import re
import tarfile
import urllib.request
from typing import List, Tuple

import torch
from torch.utils.data import Dataset

from .tokenizer import Vocabulary

IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"


def download_imdb(data_dir: str = "./data") -> str:
    os.makedirs(data_dir, exist_ok=True)
    archive = os.path.join(data_dir, "aclImdb_v1.tar.gz")
    extract_dir = os.path.join(data_dir, "aclImdb")

    if not os.path.exists(extract_dir):
        if not os.path.exists(archive):
            print("Downloading IMDb dataset (~84 MB) …", flush=True)
            urllib.request.urlretrieve(IMDB_URL, archive)
            print("  Download complete.")
        print("Extracting …", flush=True)
        with tarfile.open(archive) as tar:
            tar.extractall(data_dir)
        print("  Extraction complete.")
    return extract_dir


def _read_split(root: str, split: str) -> Tuple[List[str], List[int]]:
    texts, labels = [], []
    for label, sentiment in enumerate(["neg", "pos"]):
        folder = os.path.join(root, split, sentiment)
        for fname in os.listdir(folder):
            if fname.endswith(".txt"):
                with open(os.path.join(folder, fname), encoding="utf-8") as f:
                    texts.append(f.read())
                labels.append(label)
    return texts, labels


def load_imdb(data_dir: str = "./data") -> Tuple:
    root = download_imdb(data_dir)
    train_texts, train_labels = _read_split(root, "train")
    test_texts,  test_labels  = _read_split(root, "test")
    return (train_texts, train_labels), (test_texts, test_labels)


class IMDbDataset(Dataset):
    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        vocab: Vocabulary,
        max_len: int = 256,
    ) -> None:
        self.labels  = labels
        self.max_len = max_len
        self.encoded = [vocab.encode(t, max_len=max_len) for t in texts]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        seq = self.encoded[idx]
        pad = self.max_len - len(seq)
        seq = seq + [0] * pad
        return (
            torch.tensor(seq, dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )
