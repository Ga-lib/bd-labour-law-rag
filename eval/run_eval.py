"""Evaluate the RAG system on the labelled question set.

Part A - retrieval (no LLM): every chunking strategy x retrieval mode, on in-scope
         questions. Metrics: hit@k, recall@k, MRR.
Part B - generation (LLM): the production config answers every question; a separate
         judge model scores in-scope answers with RAGAS-style metrics; out-of-scope
         questions check that the system refuses.

Usage:
  uv run python eval/run_eval.py                  # full run (needs GROQ_API_KEY)
  uv run python eval/run_eval.py --retrieval-only # free, no API key
  uv run python eval/run_eval.py --limit 5        # quick check
Writes eval/results/{retrieval.json, generation.jsonl, summary.json, summary.md}.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from groq import RateLimitError

from rag.config import get_settings
from rag.eval.judge import JUDGE_SYSTEM, build_judge_prompt, parse_verdict
from rag.eval.metrics import mean_or_none, retrieval_scores
from rag.generate.answer import GroqLLM, generate_answer
from rag.pipeline import RAGPipeline

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
PARTIAL = ROOT / ".partial.jsonl"  # finished answers of a run stopped by the daily limit
CONFIGS = {  # name -> (mode, rerank)
    "dense": ("dense", False),
    "bm25": ("bm25", False),
    "hybrid": ("hybrid", False),
    "hybrid+rerank": ("hybrid", True),
}


def load_questions(limit: int | None) -> list[dict]:
    qs = [json.loads(line) for line in (ROOT / "questions.jsonl").open(encoding="utf-8")]
    return qs[:limit] if limit else qs


def part_a(questions: list[dict], k: int) -> dict:
    in_scope = [q for q in questions if q["expected_sections"]]
    table: dict[str, dict[str, dict[str, float]]] = {}
    for strategy in ["structure", "fixed"]:
        retriever = RAGPipeline.from_settings(
            strategy=strategy, use_reranker=True, with_llm=False
        ).retriever
        for name, (mode, rerank) in CONFIGS.items():
            t = time.perf_counter()
            rows = [
                retrieval_scores(
                    [h.chunk for h in retriever.retrieve(q["question"], k, mode, rerank)],
                    q["expected_sections"],
                )
                for q in in_scope
            ]
            ms = (time.perf_counter() - t) / len(in_scope) * 1000
            table.setdefault(strategy, {})[name] = {
                f"hit@{k}": mean_or_none([r["hit"] for r in rows]),
                f"recall@{k}": mean_or_none([r["recall"] for r in rows]),
                "mrr": mean_or_none([r["mrr"] for r in rows]),
                "ms_per_query": round(ms, 1),
            }
        retriever.store.client.close()  # release the embedded Qdrant lock
    return {"k": k, "n_questions": len(in_scope), "results": table}


def run_resumable(questions: list[dict], evaluate, partial: Path) -> tuple[list[dict], dict]:
    """Evaluate each question once, saving as we go; answers already in `partial` are reused.

    `evaluate(question)` returns (record, usage). The free plan's daily request limit can stop
    a run half-way, and starting again from zero would spend the next day's limit too.
    """
    done: dict[str, dict] = {}
    if partial.exists():
        done = {r["record"]["id"]: r for r in map(json.loads, partial.open(encoding="utf-8"))}
    usage: dict[str, dict[str, int]] = {}
    records = []
    for i, q in enumerate(questions, 1):
        row = done.get(q["id"])
        reused = row is not None
        if row is None:
            record, used = evaluate(q)
            row = {"record": record, "usage": used}
            with partial.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        rec = row["record"]
        records.append(rec)
        for model, counts in row["usage"].items():
            total = usage.setdefault(model, dict.fromkeys(counts, 0))
            for k, n in counts.items():
                total[k] += n
        print(f"[{i}/{len(questions)}] {q['id']} refused={rec['refused']} "
              f"scores={rec.get('scores')}{' (saved)' if reused else ''}", flush=True)  # fmt: skip
    return records, usage


def part_b(questions: list[dict], s) -> tuple[list[dict], dict]:
    key = s.require_groq_key()
    pipe = RAGPipeline.from_settings(s, with_llm=False)  # production config
    gen = GroqLLM(key, s.groq_model, reasoning_effort=s.groq_reasoning_effort,
                  tpm=s.groq_tpm_limit)  # fmt: skip
    judge = GroqLLM(key, s.judge_model, reasoning_effort=s.judge_reasoning_effort,
                    json_mode=True, tpm=s.groq_tpm_limit)  # fmt: skip

    def evaluate(q: dict) -> tuple[dict, dict]:
        before = {"generator": dict(gen.usage), "judge": dict(judge.usage)}
        t = time.perf_counter()
        hits = pipe.retriever.retrieve(q["question"], s.top_k, pipe.mode)
        a = generate_answer(q["question"], hits, gen)
        rec = {
            **q,
            "answer": a.answer,
            "refused": a.refused,
            "citations": [c.citation for c in a.citations],
            "cited_sections": sorted({hits[c.marker - 1].chunk.section_id for c in a.citations}),
            "retrieved_sections": [h.chunk.section_id for h in hits],
            "invalid_markers": a.invalid_markers,
            "latency_s": round(time.perf_counter() - t, 2),
        }
        if q["expected_sections"]:
            rec["cites_expected"] = bool(set(rec["cited_sections"]) & set(q["expected_sections"]))
            try:
                raw = judge.complete(
                    JUDGE_SYSTEM, build_judge_prompt(q["question"], a.contexts, a.answer,
                                                     q["reference"]))  # fmt: skip
                v = parse_verdict(raw)
                rec["scores"] = v.scores(len(a.contexts))
                rec["judge"] = v.model_dump()
            except RateLimitError:  # not a bad reply: stop here and resume later
                raise
            except Exception as e:  # one bad judge reply must not sink the run
                rec["scores"], rec["judge_error"] = None, repr(e)[:300]
        after = {"generator": gen.usage, "judge": judge.usage}
        return rec, {m: {k: n - before[m][k] for k, n in after[m].items()} for m in after}

    return run_resumable(questions, evaluate, PARTIAL)


def summarize_b(records: list[dict]) -> dict:
    ins = [r for r in records if r["expected_sections"]]
    oos = [r for r in records if not r["expected_sections"]]
    scored = [r["scores"] for r in ins if r.get("scores")]

    def m(key: str):
        return mean_or_none([sc[key] for sc in scored])

    return {
        "n_in_scope": len(ins),
        "n_out_of_scope": len(oos),
        "n_judged": len(scored),
        "faithfulness": m("faithfulness"),
        "context_precision": m("context_precision"),
        "context_recall": m("context_recall"),
        "answer_correctness": m("answer_correctness"),
        "citation_accuracy": mean_or_none([float(r["cites_expected"]) for r in ins]),
        "false_refusal_rate": mean_or_none([float(r["refused"]) for r in ins]),
        "oos_refusal_rate": mean_or_none([float(r["refused"]) for r in oos]),
        "invalid_citation_answers": sum(bool(r["invalid_markers"]) for r in records),
        "median_latency_s": sorted(r["latency_s"] for r in records)[len(records) // 2],
    }


def to_markdown(a: dict, b: dict | None, s) -> str:
    k = a["k"]
    lines = [f"## Retrieval ({a['n_questions']} in-scope questions, top-{k})\n",
             f"| Chunking | Retriever | Hit@{k} | Recall@{k} | MRR | ms/query |",
             "|---|---|---|---|---|---|"]  # fmt: skip
    for strat, rows in a["results"].items():
        for name, r in rows.items():
            lines.append(f"| {strat} | {name} | {r[f'hit@{k}']:.3f} | {r[f'recall@{k}']:.3f} "
                         f"| {r['mrr']:.3f} | {r['ms_per_query']} |")  # fmt: skip
    if b:
        g = b["summary"]
        lines += [
            f"\n## Generation (structure + hybrid + rerank, generator `{s.groq_model}`, "
            f"judge `{s.judge_model}`)\n",
            "| Metric | Score |", "|---|---|",
            f"| Faithfulness | {g['faithfulness']} |",
            f"| Context precision | {g['context_precision']} |",
            f"| Context recall | {g['context_recall']} |",
            f"| Answer correctness | {g['answer_correctness']} |",
            f"| Cites an expected section | {g['citation_accuracy']} |",
            f"| Refuses out-of-scope ({g['n_out_of_scope']} q) | {g['oos_refusal_rate']} |",
            f"| False refusals (in-scope) | {g['false_refusal_rate']} |",
            f"| Answers with invented citation markers | {g['invalid_citation_answers']} |",
            f"| Median end-to-end latency (s) | {g['median_latency_s']} |",
            f"\nJudged {g['n_judged']}/{g['n_in_scope']} in-scope answers. "
            f"Token usage: {json.dumps(b['usage'])}",
        ]  # fmt: skip
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    s = get_settings()
    questions = load_questions(args.limit)
    RESULTS.mkdir(exist_ok=True)

    a = part_a(questions, s.top_k)
    (RESULTS / "retrieval.json").write_text(json.dumps(a, indent=2))
    b = None
    if not args.retrieval_only:
        try:
            records, usage = part_b(questions, s)
        except RateLimitError as e:
            raise SystemExit(f"Stopped by the Groq rate limit; run again to resume. {e}") from e
        with (RESULTS / "generation.jsonl").open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        b = {"summary": summarize_b(records), "usage": usage}
        (RESULTS / "summary.json").write_text(json.dumps(b, indent=2))
        PARTIAL.write_text("")  # complete: the next run starts fresh
    md = to_markdown(a, b, s)
    (RESULTS / "summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
