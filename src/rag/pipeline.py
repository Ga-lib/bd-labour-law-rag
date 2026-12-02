"""Wire the pieces together: load chunks + indexes, retrieve, answer."""

from __future__ import annotations

import json
from pathlib import Path

from rag.config import Settings, get_settings
from rag.generate.answer import LLM, Answer, GroqLLM, generate_answer
from rag.index.bm25 import BM25Index
from rag.index.embed import Embedder, FastEmbedEmbedder
from rag.index.store import VectorStore
from rag.ingest.models import Chunk
from rag.retrieve.hybrid import CrossEncoderReranker, HybridRetriever, Mode, Reranker


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]


def paths(s: Settings, strategy: str) -> dict[str, Path]:
    return {
        "chunks": s.processed_data_dir / f"chunks_{strategy}.jsonl",
        "qdrant": s.qdrant_path / strategy,
        "bm25": s.qdrant_path / f"bm25_{strategy}.json",
    }


def build_indexes(
    s: Settings, strategy: str, embedder: Embedder | None = None
) -> tuple[list[Chunk], VectorStore, BM25Index]:
    p = paths(s, strategy)
    chunks = load_chunks(p["chunks"])
    embedder = embedder or FastEmbedEmbedder(s.embedding_model, s.model_cache_dir)
    p["qdrant"].mkdir(parents=True, exist_ok=True)
    store = VectorStore.open(p["qdrant"], s.collection_name)
    store.build(chunks, embedder)
    bm25 = BM25Index.from_texts([c.chunk_id for c in chunks], [c.text for c in chunks])
    bm25.save(p["bm25"])
    return chunks, store, bm25


class RAGPipeline:
    def __init__(self, retriever: HybridRetriever, llm: LLM | None, top_k: int, mode: Mode):
        self.retriever, self.llm, self.top_k, self.mode = retriever, llm, top_k, mode

    @classmethod
    def from_settings(
        cls,
        s: Settings | None = None,
        *,
        strategy: str | None = None,
        mode: Mode | None = None,
        use_reranker: bool | None = None,
        with_llm: bool = True,
    ) -> RAGPipeline:
        s = s or get_settings()
        strategy = strategy or s.chunk_strategy
        p = paths(s, strategy)
        chunks = load_chunks(p["chunks"])
        embedder = FastEmbedEmbedder(s.embedding_model, s.model_cache_dir)
        store = VectorStore.open(p["qdrant"], s.collection_name)
        bm25 = BM25Index.load(p["bm25"])
        rerank = s.use_reranker if use_reranker is None else use_reranker
        reranker: Reranker | None = (
            CrossEncoderReranker(s.reranker_model, s.model_cache_dir) if rerank else None
        )
        retriever = HybridRetriever(chunks, embedder, store, bm25, reranker, s.candidate_k, s.rrf_k)
        llm = (
            GroqLLM(s.require_groq_key(), s.groq_model, reasoning_effort=s.groq_reasoning_effort)
            if with_llm
            else None
        )
        return cls(retriever, llm, s.top_k, mode or s.retrieval_mode)

    def ask(self, question: str) -> Answer:
        if self.llm is None:
            raise RuntimeError("Pipeline was built without an LLM (with_llm=False).")
        hits = self.retriever.retrieve(question, self.top_k, self.mode)
        return generate_answer(question, hits, self.llm)
