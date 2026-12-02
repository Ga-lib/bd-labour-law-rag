"""BM25 keyword index, written from scratch (~60 lines) so the scoring is visible.

score(q, d) = sum over query terms t of
    IDF(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))

- IDF rewards rare terms ("gratuity" matters more than "worker").
- k1 caps how much repeating a term helps (term-frequency saturation).
- b normalises for document length, so long sections don't win by default.

Why keep keyword search next to embeddings? Legal questions contain exact tokens
(section numbers, defined terms) that embeddings blur together.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import snowballstemmer

_STEM = snowballstemmer.stemmer("english")
_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be by for from has have he his in is it its of on or shall "
    "such that the this to under was were which will with any all may not no".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumerics, drop stopwords, stem ('wages' -> 'wage').

    Numbers are kept as tokens, so "section 234" can match the text "234".
    """
    words = [w for w in _TOKEN.findall(text.lower()) if w not in STOPWORDS]
    return _STEM.stemWords(words)


class BM25Index:
    def __init__(self, ids: list[str], docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.ids = ids
        self.k1, self.b = k1, b
        self.tfs = [Counter(d) for d in docs]
        self.lens = [len(d) for d in docs]
        self.avgdl = sum(self.lens) / max(len(docs), 1)
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        # BM25+ style IDF, always positive
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    @classmethod
    def from_texts(cls, ids: list[str], texts: list[str]) -> BM25Index:
        return cls(ids, [tokenize(t) for t in texts])

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        q = tokenize(query)
        scores: list[tuple[str, float]] = []
        for i, tf in enumerate(self.tfs):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * self.lens[i] / self.avgdl)
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            if s > 0:
                scores.append((self.ids[i], s))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]

    def save(self, path: Path) -> None:
        data = {"ids": self.ids, "k1": self.k1, "b": self.b, "tfs": self.tfs, "lens": self.lens}
        path.write_text(json.dumps(data))

    @classmethod
    def load(cls, path: Path) -> BM25Index:
        d = json.loads(path.read_text())
        docs = [[t for t, c in tf.items() for _ in range(c)] for tf in d["tfs"]]
        return cls(d["ids"], docs, d["k1"], d["b"])
