"""Hybrid retrieval: dense + BM25 -> Reciprocal Rank Fusion -> (optional) rerank.

Why RRF instead of adding scores? Cosine similarities (~0.6-0.9) and BM25 scores
(~0-40) are on unrelated scales. RRF ignores raw scores and uses only rank:

    rrf(d) = sum over retrievers r of 1 / (k + rank_r(d))

k=60 (from the original paper) damps the gap between rank 1 and rank 2, so a chunk
ranked well by *both* retrievers beats one ranked first by only one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal, Protocol

from rag.index.bm25 import BM25Index
from rag.index.embed import Embedder
from rag.index.store import VectorStore
from rag.ingest.models import Chunk

Mode = Literal["hybrid", "dense", "bm25"]

# "section 27", "sec. 2A", "s. 100", "§234"
SECTION_REF = re.compile(r"(?:\bsection|\bsec\.?|\bs\.|§)\s*(\d{1,3}[A-Z]?)\b", re.IGNORECASE)

# Title of the section that says which employers a whole chapter covers (§232, §274).
CHAPTER_SCOPE_TITLE = "application of the chapter"


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


@dataclass
class Retrieved:
    chunk: Chunk
    score: float
    ranks: dict[str, int] = field(default_factory=dict)  # retriever name -> 1-based rank


def rrf(ranked_lists: dict[str, list[str]], k: int = 60) -> list[tuple[str, float, dict]]:
    scores: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    for name, ids in ranked_lists.items():
        for r, cid in enumerate(ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + r)
            ranks.setdefault(cid, {})[name] = r
    order = sorted(scores, key=lambda c: scores[c], reverse=True)
    return [(c, scores[c], ranks[c]) for c in order]


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder,
        store: VectorStore,
        bm25: BM25Index,
        reranker: Reranker | None = None,
        candidate_k: int = 20,
        rrf_k: int = 60,
    ):
        self.by_id = {c.chunk_id: c for c in chunks}
        self.by_section: dict[str, list[str]] = {}
        for c in chunks:
            self.by_section.setdefault(c.section_id.upper(), []).append(c.chunk_id)
        self.scope_of: dict[str, Chunk] = {}  # chapter -> its "Application of the Chapter"
        for c in chunks:
            is_scope = c.section_title.lower() == CHAPTER_SCOPE_TITLE
            if c.strategy == "structure" and c.chapter and is_scope:
                self.scope_of.setdefault(c.chapter, c)
        self.embedder, self.store, self.bm25 = embedder, store, bm25
        self.reranker = reranker
        self.candidate_k, self.rrf_k = candidate_k, rrf_k

    def retrieve(
        self, query: str, k: int = 5, mode: Mode = "hybrid", rerank: bool = True
    ) -> list[Retrieved]:
        lists: dict[str, list[str]] = {}
        if mode in ("hybrid", "dense"):
            qv = self.embedder.embed_query(query)
            lists["dense"] = [cid for cid, _ in self.store.search(qv, self.candidate_k)]
        if mode in ("hybrid", "bm25"):
            lists["bm25"] = [cid for cid, _ in self.bm25.search(query, self.candidate_k)]

        # Metadata routing: an explicit "section 27" in the question is a strong signal
        # no retriever should have to guess. Its chunks join as a third ranked list.
        refs = [m.upper() for m in SECTION_REF.findall(query)]
        routed = [cid for r in refs for cid in self.by_section.get(r, [])]
        if routed:
            lists["section_ref"] = routed

        fused = rrf(lists, self.rrf_k)[: self.candidate_k]
        results = [Retrieved(self.by_id[cid], s, r) for cid, s, r in fused]

        if rerank and self.reranker and results:
            # Cross-encoder reads (query, chunk) together: slower but far more precise
            # than comparing two independent vectors, so we run it on ~20 candidates only.
            scores = self.reranker.score(query, [r.chunk.text for r in results])
            for r, s in zip(results, scores, strict=True):
                r.score = s
            if routed:  # never let the reranker drop a section the user named
                for r in results:
                    if "section_ref" in r.ranks:
                        r.score += 1e6
            results.sort(key=lambda r: r.score, reverse=True)
        return self._with_chapter_scope(results[:k], k)

    def _with_chapter_scope(self, hits: list[Retrieved], k: int) -> list[Retrieved]:
        """Give the last place to the section saying who the best hit's chapter covers.

        Other sections only say "every company to which this Chapter applies", so the
        condition lives in a section that shares few words with the question.
        """
        scope = self.scope_of.get(hits[0].chunk.chapter or "") if hits else None
        if scope is None or k < 2 or any(h.chunk.section_id == scope.section_id for h in hits):
            return hits
        if len(hits) == k:
            if "section_ref" in hits[-1].ranks:  # never drop a section the user named
                return hits
            hits = hits[:-1]
        return [*hits, Retrieved(scope, hits[-1].score, {"chapter_scope": 1})]


class CrossEncoderReranker:
    def __init__(self, model_name: str, cache_dir=None):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model = TextCrossEncoder(model_name=model_name, cache_dir=str(cache_dir or ""))

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self.model.rerank(query, texts)]
