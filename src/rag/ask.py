"""CLI: python -m rag.ask "How much notice must a permanent worker give to resign?"

Options:
  --retrieve-only   show retrieved chunks, no LLM call (no API key needed)
  --mode            hybrid | dense | bm25
  --no-rerank       skip the cross-encoder
"""

import argparse

from rag.pipeline import RAGPipeline


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="+")
    ap.add_argument("--mode", choices=["hybrid", "dense", "bm25"])
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--retrieve-only", action="store_true")
    args = ap.parse_args()
    q = " ".join(args.question)

    pipe = RAGPipeline.from_settings(
        mode=args.mode,
        use_reranker=False if args.no_rerank else None,
        with_llm=not args.retrieve_only,
    )
    if args.retrieve_only:
        for i, h in enumerate(pipe.retriever.retrieve(q, pipe.top_k, pipe.mode), 1):
            c = h.chunk
            print(f"[{i}] {c.citation:<16} p.{c.page_start:<4} {h.ranks}  {c.section_title}")
        return

    a = pipe.ask(q)
    print(f"Q: {q}\n\nA: {a.answer}\n")
    for c in a.citations:
        print(f"  [{c.marker}] {c.citation} — {c.section_title} (p. {c.pages})")
    if a.invalid_markers:
        print(f"  ! removed invalid citation markers: {a.invalid_markers}")


if __name__ == "__main__":
    main()
