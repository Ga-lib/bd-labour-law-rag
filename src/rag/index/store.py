"""Dense vector store: Qdrant in embedded (local) mode - no server to run."""

from __future__ import annotations

from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from rag.index.embed import Embedder
from rag.ingest.models import Chunk


class VectorStore:
    def __init__(self, client: QdrantClient, collection: str):
        self.client = client
        self.collection = collection

    @classmethod
    def open(cls, path: Path | None, collection: str) -> VectorStore:
        """path=None gives an in-memory store (tests)."""
        client = QdrantClient(location=":memory:") if path is None else QdrantClient(path=str(path))
        return cls(client, collection)

    def build(self, chunks: list[Chunk], embedder: Embedder, batch: int = 64) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config=VectorParams(size=embedder.dim, distance=Distance.COSINE),
        )
        for start in range(0, len(chunks), batch):
            part = chunks[start : start + batch]
            vecs = embedder.embed_documents([c.text for c in part])
            self.client.upsert(
                self.collection,
                points=[
                    PointStruct(id=start + i, vector=v, payload={"chunk_id": c.chunk_id})
                    for i, (c, v) in enumerate(zip(part, vecs, strict=True))
                ],
            )

    def search(self, query_vector: list[float], k: int) -> list[tuple[str, float]]:
        res = self.client.query_points(self.collection, query=query_vector, limit=k)
        return [(p.payload["chunk_id"], p.score) for p in res.points]
