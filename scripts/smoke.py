"""End-to-end smoke test on the real Act (run in CI, where models and Groq are reachable).

1. Retrieval check: for a few questions with a known answer section, compare
   dense / bm25 / hybrid / hybrid+rerank and report the rank of the right section.
2. Answer check: full RAG answers with citations (needs GROQ_API_KEY).
Prints Markdown (CI appends it to the job summary). Exits 1 if hybrid+rerank misses
an expected section in the top-k, so retrieval regressions fail the build.
"""

from __future__ import annotations

import os
import sys

from rag.config import get_settings
from rag.generate.answer import GroqLLM, generate_answer
from rag.pipeline import RAGPipeline

CASES = [
    ("How many days notice must a permanent worker give to resign?", "27"),
    ("What is the maximum number of hours an adult worker may work in a day?", "100"),
    ("For how long is a woman worker entitled to maternity benefit?", "46"),
    ("How is compensation calculated when a worker is retrenched?", "20"),
    ("What does section 234 say?", "234"),
    ("Can a child be employed in an establishment?", "34"),
]
OUT_OF_SCOPE = "What is the corporate income tax rate in Bangladesh?"


def rank_of(hits, section_id: str) -> int | None:
    for i, h in enumerate(hits, 1):
        if h.chunk.section_id == section_id:
            return i
    return None


def main() -> int:
    s = get_settings()
    k = s.top_k
    # One pipeline: embedded Qdrant locks its folder, so the index is opened once and
    # reranking is switched per query instead.
    retriever = RAGPipeline.from_settings(s, use_reranker=True, with_llm=False).retriever
    configs = {  # name -> (mode, rerank)
        "dense": ("dense", False),
        "bm25": ("bm25", False),
        "hybrid": ("hybrid", False),
        "hybrid+rerank": ("hybrid", True),
    }

    print(f"## Retrieval: rank of the correct section in top-{k}\n")
    print("| Question | Expected | " + " | ".join(configs) + " |")
    print("|---|---|" + "---|" * len(configs))
    misses = 0
    for q, sec in CASES:
        row = []
        for name, (mode, rerank) in configs.items():
            r = rank_of(retriever.retrieve(q, k, mode, rerank), sec)
            row.append(str(r) if r else "—")
            if name == "hybrid+rerank" and r is None:
                misses += 1
        print(f"| {q} | §{sec} | " + " | ".join(row) + " |")

    key = os.environ.get("GROQ_API_KEY")
    if not key:
        print("\n_GROQ_API_KEY not set: skipping answer generation._")
        return 1 if misses else 0

    llm = GroqLLM(key, s.groq_model, reasoning_effort=s.groq_reasoning_effort)
    print(f"\n## Answers ({s.groq_model}, hybrid+rerank, top-{k})\n")
    for q in [c[0] for c in CASES[:3]] + [OUT_OF_SCOPE]:
        a = generate_answer(q, retriever.retrieve(q, k, "hybrid"), llm)
        cites = ", ".join(f"[{c.marker}] {c.citation} p.{c.pages}" for c in a.citations)
        print(
            f"**Q:** {q}\n\n**A:** {a.answer}\n\n_Citations:_ {cites or 'none'}"
            f"{'  _(refused)_' if a.refused else ''}"
            f"{f'  ⚠ invalid markers {a.invalid_markers}' if a.invalid_markers else ''}\n"
        )
    return 1 if misses else 0


if __name__ == "__main__":
    sys.exit(main())
