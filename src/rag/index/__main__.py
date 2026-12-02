"""CLI: python -m rag.index [--strategy structure|fixed|all]

Embeds chunks into Qdrant and builds the BM25 index.
"""

import argparse
import time

from rag.config import get_settings
from rag.index.embed import FastEmbedEmbedder
from rag.pipeline import build_indexes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=["structure", "fixed", "all"], default="all")
    args = ap.parse_args()
    s = get_settings()
    embedder = FastEmbedEmbedder(s.embedding_model, s.model_cache_dir)
    for strategy in ["structure", "fixed"] if args.strategy == "all" else [args.strategy]:
        t = time.perf_counter()
        chunks, _, _ = build_indexes(s, strategy, embedder)
        print(f"{strategy:<10} indexed {len(chunks)} chunks in {time.perf_counter() - t:.1f}s")


if __name__ == "__main__":
    main()
