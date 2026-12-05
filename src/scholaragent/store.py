"""A small, dependency-light vector store for evidence passages.

Uses hashed TF-IDF vectors and cosine similarity. That is enough to retrieve
evidence for a sub-question and keeps the project runnable without a GPU or
an embeddings API. Swap `embed` for a neural embedding model if you have one.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

import numpy as np

from .state import Passage

STOPWORDS = set(
    "a an the and or of to in on for with by from as at is are was were be been being this that these those "
    "it its into than then there their they we our you your can could may might will would should using use "
    "used based via such also more most not no only other over under between both each which while what when "
    "where who how why do does did has have had".split()
)
TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


def chunk_text(text: str, words_per_chunk: int = 120, overlap: int = 30) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(1, words_per_chunk - overlap)
    return [" ".join(words[i:i + words_per_chunk]) for i in range(0, max(1, len(words) - overlap), step)]


class VectorStore:
    def __init__(self, dims: int = 4096):
        self.dims = dims
        self.passages: dict[str, Passage] = {}
        self._vectors: dict[str, np.ndarray] = {}
        self._doc_freq: Counter[str] = Counter()

    def _bucket(self, token: str) -> int:
        return int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dims

    def _embed(self, text: str) -> np.ndarray:
        counts = Counter(tokenize(text))
        n_docs = max(1, len(self.passages))
        vec = np.zeros(self.dims, dtype=np.float32)
        for token, tf in counts.items():
            idf = math.log((1 + n_docs) / (1 + self._doc_freq.get(token, 0))) + 1
            vec[self._bucket(token)] += (1 + math.log(tf)) * idf
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def add(self, passage: Passage) -> None:
        if passage.id in self.passages:
            return
        self.passages[passage.id] = passage
        self._doc_freq.update(set(tokenize(passage.text)))
        self._vectors[passage.id] = self._embed(passage.text)

    def search(self, query: str, k: int = 5, paper_ids: set[str] | None = None) -> list[tuple[Passage, float]]:
        q = self._embed(query)
        scored = [
            (self.passages[pid], float(vec @ q))
            for pid, vec in self._vectors.items()
            if paper_ids is None or self.passages[pid].paper_id in paper_ids
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return [item for item in scored[:k] if item[1] > 0]

    def get(self, passage_id: str) -> Passage | None:
        return self.passages.get(passage_id)

    def __len__(self) -> int:
        return len(self.passages)
