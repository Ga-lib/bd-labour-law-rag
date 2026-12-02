"""LLM-as-a-judge implementing the RAGAS metric definitions in ONE call per question.

RAGAS itself makes several LLM calls per metric. On a free tier (8K tokens/min) that
is the difference between a 20-minute and a 2-hour run, so the judge returns all
verdicts as one JSON object and the scores are computed in code (metrics.py), where
they are deterministic and unit-tested.

The judge model is deliberately different from the generator, so the system is not
grading its own answers.
"""

from __future__ import annotations

import json
import re

from pydantic import BaseModel, Field

from rag.eval.metrics import average_precision, ratio

JUDGE_SYSTEM = """You are a strict evaluator of a question-answering system about the \
Bangladesh Labour Act, 2006. You will receive a QUESTION, the numbered CONTEXTS the system \
retrieved, the system's ANSWER, and a REFERENCE answer written by a human expert.

Return ONLY a JSON object with exactly these keys:
{
  "answer_claims": [{"claim": str, "supported": bool}],
  "context_relevance": [bool, ...],
  "reference_statements": [{"statement": str, "in_contexts": bool}],
  "correctness": "correct" | "partial" | "incorrect"
}

Definitions:
- answer_claims: split the ANSWER into short atomic factual claims (ignore citation
  markers like [1]). supported=true only if the claim can be inferred from the CONTEXTS
  alone, without outside knowledge.
- context_relevance: one boolean per CONTEXT, in order. true if that context contains
  information needed to produce the REFERENCE answer.
- reference_statements: split the REFERENCE into short atomic statements.
  in_contexts=true if the statement can be found in or inferred from the CONTEXTS.
- correctness: compare the ANSWER with the REFERENCE. "correct" if all key facts
  (numbers, days, conditions) match, "partial" if some key facts are missing or
  imprecise but nothing is contradicted, "incorrect" if any key fact is wrong or the
  answer refuses when the reference has an answer."""


class Claim(BaseModel):
    claim: str
    supported: bool


class Statement(BaseModel):
    statement: str
    in_contexts: bool


class Verdict(BaseModel):
    answer_claims: list[Claim] = Field(default_factory=list)
    context_relevance: list[bool] = Field(default_factory=list)
    reference_statements: list[Statement] = Field(default_factory=list)
    correctness: str = "incorrect"

    def scores(self, n_contexts: int) -> dict[str, float | None]:
        rel = (self.context_relevance + [False] * n_contexts)[:n_contexts]
        return {
            "faithfulness": ratio([c.supported for c in self.answer_claims]),
            "context_precision": average_precision(rel),
            "context_recall": ratio([s.in_contexts for s in self.reference_statements]),
            "answer_correctness": {"correct": 1.0, "partial": 0.5}.get(self.correctness, 0.0),
        }


def build_judge_prompt(question: str, contexts: list[str], answer: str, reference: str) -> str:
    ctx = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, start=1))
    return (
        f"QUESTION:\n{question}\n\nCONTEXTS:\n{ctx}\n\nANSWER:\n{answer}\n\nREFERENCE:\n{reference}"
    )


def parse_verdict(raw: str) -> Verdict:
    """Parse the judge's JSON, tolerating code fences or text around the object."""
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        raise ValueError(f"judge returned no JSON object: {raw[:200]!r}")
    return Verdict.model_validate(json.loads(m.group(0)))
