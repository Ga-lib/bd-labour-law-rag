import importlib.util
import json
from pathlib import Path

import pytest

from rag.eval.judge import Verdict, build_judge_prompt, parse_verdict
from rag.eval.metrics import average_precision, retrieval_scores
from rag.generate.answer import TokenRateLimiter
from rag.ingest.models import Chunk


def _c(sid, covered=None):
    return Chunk(chunk_id=sid, section_id=sid, section_title="t", citation=f"§{sid}", text="x",
                 body="x", page_start=1, page_end=1, strategy="structure",
                 covered_sections=covered or [sid])  # fmt: skip


def test_retrieval_scores():
    r = retrieval_scores([_c("5"), _c("27"), _c("26")], ["26", "27"])
    assert r == {"hit": 1.0, "recall": 1.0, "mrr": 0.5}
    assert retrieval_scores([_c("1")], ["27"]) == {"hit": 0.0, "recall": 0.0, "mrr": 0.0}


def test_retrieval_uses_covered_sections_for_fixed_windows():
    window = _c("26", covered=["26", "27"])  # straddles two sections
    assert retrieval_scores([window], ["27"])["mrr"] == 1.0


@pytest.mark.parametrize(
    "rel,expected",
    [([True, False, True], (1 + 2 / 3) / 2), ([False, True, True], (1 / 2 + 2 / 3) / 2),
     ([False, False], 0.0), ([True], 1.0)],
)  # fmt: skip
def test_average_precision(rel, expected):
    assert average_precision(rel) == pytest.approx(expected)


def test_verdict_scores():
    v = Verdict(
        answer_claims=[{"claim": "a", "supported": True}, {"claim": "b", "supported": False}],
        context_relevance=[False, True],
        reference_statements=[{"statement": "s", "in_contexts": True}],
        correctness="partial",
    )
    sc = v.scores(n_contexts=3)  # short relevance list is padded with False
    assert sc == {"faithfulness": 0.5, "context_precision": 0.5, "context_recall": 1.0,
                  "answer_correctness": 0.5}  # fmt: skip


def test_refusal_answer_has_no_faithfulness_score():
    assert Verdict(answer_claims=[]).scores(2)["faithfulness"] is None


def test_parse_verdict_tolerates_fences():
    obj = {"answer_claims": [], "context_relevance": [True], "reference_statements": [],
           "correctness": "correct"}  # fmt: skip
    v = parse_verdict(f"```json\n{json.dumps(obj)}\n```")
    assert v.correctness == "correct" and v.context_relevance == [True]
    with pytest.raises(ValueError):
        parse_verdict("no json here")


def test_judge_prompt_numbers_contexts():
    p = build_judge_prompt("Q", ["ctx a", "ctx b"], "ans", "ref")
    assert "[1] ctx a" in p and "[2] ctx b" in p and p.endswith("REFERENCE:\nref")


def test_rate_limiter_waits_for_window():
    now = [0.0]
    slept = []

    def sleep(d):
        slept.append(d)
        now[0] += d

    lim = TokenRateLimiter(tpm=1000, clock=lambda: now[0], sleep=sleep)
    lim.wait(600)
    lim.record(600)
    now[0] = 10
    lim.wait(300)  # 900 <= 1000: no wait
    assert slept == []
    lim.record(300)
    lim.wait(500)  # would be 1400: must wait until the first event leaves the window
    assert slept and now[0] >= 60


def _load_run_eval():
    path = Path(__file__).parents[1] / "eval" / "run_eval.py"
    spec = importlib.util.spec_from_file_location("run_eval", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_stopped_evaluation_resumes_without_repeating_questions(tmp_path):
    run_eval = _load_run_eval()
    questions = [{"id": f"q{i}"} for i in range(3)]
    partial, asked = tmp_path / "partial.jsonl", []

    def evaluate(q, stop_at=None):
        if q["id"] == stop_at:
            raise RuntimeError("daily limit")
        asked.append(q["id"])
        return {**q, "refused": False}, {"generator": {"calls": 1}}

    with pytest.raises(RuntimeError):
        run_eval.run_resumable(questions, lambda q: evaluate(q, "q2"), partial)
    records, usage = run_eval.run_resumable(questions, evaluate, partial)
    assert asked == ["q0", "q1", "q2"]  # nothing asked twice
    assert [r["id"] for r in records] == ["q0", "q1", "q2"]
    assert usage == {"generator": {"calls": 3}}  # totals cover both runs
