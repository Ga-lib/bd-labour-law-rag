"""Metric definitions.

Retrieval (deterministic, needs only labelled sections):
  hit@k      - did ANY expected section appear in the top-k chunks?
  recall@k   - fraction of expected sections that appeared in the top-k
  MRR        - 1 / rank of the first chunk containing an expected section

Generation (RAGAS definitions, scored by an LLM judge - see judge.py):
  faithfulness       - share of the answer's claims supported by the retrieved contexts
  context precision  - are the relevant contexts ranked at the top? (average precision)
  context recall     - share of reference-answer statements found in the contexts
  answer correctness - judge's verdict vs the reference answer (1 / 0.5 / 0)
"""

from __future__ import annotations

from statistics import mean

from rag.ingest.models import Chunk


def sections_of(chunk: Chunk) -> list[str]:
    return chunk.covered_sections or [chunk.section_id]


def retrieval_scores(retrieved: list[Chunk], expected: list[str]) -> dict[str, float]:
    exp = set(expected)
    found: set[str] = set()
    first_rank = None
    for rank, c in enumerate(retrieved, start=1):
        hit = exp.intersection(sections_of(c))
        if hit and first_rank is None:
            first_rank = rank
        found |= hit
    return {
        "hit": float(bool(found)),
        "recall": len(found) / len(exp),
        "mrr": 1.0 / first_rank if first_rank else 0.0,
    }


def average_precision(relevant: list[bool]) -> float:
    """RAGAS context precision: mean of precision@i over the ranks i that are relevant.

    [T, F, T] -> (1/1 + 2/3) / 2 = 0.83 ; [F, T, T] -> (1/2 + 2/3) / 2 = 0.58
    Same contexts, different order, different score: ranking quality is what it measures.
    """
    hits, total = 0, 0.0
    for i, rel in enumerate(relevant, start=1):
        if rel:
            hits += 1
            total += hits / i
    return total / hits if hits else 0.0


def ratio(flags: list[bool]) -> float | None:
    return sum(flags) / len(flags) if flags else None


def mean_or_none(xs: list[float | None]) -> float | None:
    vals = [x for x in xs if x is not None]
    return round(mean(vals), 3) if vals else None
