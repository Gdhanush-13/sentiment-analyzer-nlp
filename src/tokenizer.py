import re
from collections import Counter
from typing import Dict, List, Optional


class Vocabulary:
    """Word-level vocabulary with special tokens."""

    PAD = "<PAD>"
    UNK = "<UNK>"

    def __init__(self) -> None:
        self.word2idx: Dict[str, int] = {self.PAD: 0, self.UNK: 1}
        self.idx2word: Dict[int, str] = {0: self.PAD, 1: self.UNK}
        self._freq: Counter = Counter()

    def build(self, texts: List[str], min_freq: int = 2, max_size: int = 25_000) -> None:
        for text in texts:
            for token in _tokenize(text):
                self._freq[token] += 1

        common = [w for w, c in self._freq.most_common(max_size) if c >= min_freq]
        for word in common:
            if word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word

    def __len__(self) -> int:
        return len(self.word2idx)

    def encode(self, text: str, max_len: Optional[int] = None) -> List[int]:
        tokens = _tokenize(text)
        ids = [self.word2idx.get(t, 1) for t in tokens]
        if max_len:
            ids = ids[:max_len]
        return ids

    def pad(self, sequences: List[List[int]], max_len: int) -> List[List[int]]:
        padded = []
        for seq in sequences:
            seq = seq[:max_len]
            padded.append(seq + [0] * (max_len - len(seq)))
        return padded


def _tokenize(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z0-9\s'!?.,]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.split()
