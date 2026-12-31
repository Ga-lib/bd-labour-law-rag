"""Retrieval + generation tests. Offline: hashing embedder, in-memory Qdrant, fake LLM."""

import pytest
from fastapi.testclient import TestClient

from rag.api import app as api_module
from rag.generate.answer import (
    REFUSAL,
    SYSTEM_PROMPT,
    build_user_prompt,
    generate_answer,
)
from rag.index.bm25 import BM25Index, tokenize
from rag.index.embed import HashingEmbedder
from rag.index.store import VectorStore
from rag.ingest.models import Chunk
from rag.pipeline import RAGPipeline
from rag.retrieve.hybrid import HybridRetriever, rrf


def _chunk(cid, sid, title, body):
    return Chunk(chunk_id=cid, section_id=sid, section_title=title, chapter="IX",
                 chapter_title="Working Hour and Leave", citation=f"§{sid}",
                 text=f"Section {sid}. {title}\n{body}", body=body,
                 page_start=1, page_end=1, strategy="structure")  # fmt: skip


CHUNKS = [
    _chunk("c27", "27", "Termination of employment by workers",
           "A permanent worker may resign by giving the employer 60 days notice in writing."),
    _chunk("c100", "100", "Daily working hour",
           "No adult worker shall ordinarily work more than eight hours in any day."),
    _chunk("c46", "46", "Right to maternity benefit",
           "Every woman worker is entitled to maternity benefit for eight weeks before and "
           "eight weeks after delivery."),
    _chunk("c234", "234", "Establishment of Participation Fund and Welfare Fund",
           "Every company shall establish a Participation Fund and a Welfare Fund."),
]  # fmt: skip


class FakeLLM:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def complete(self, system, user):
        self.calls.append((system, user))
        return self.reply


@pytest.fixture
def retriever():
    emb = HashingEmbedder()
    store = VectorStore.open(None, "test")
    store.build(CHUNKS, emb)
    bm25 = BM25Index.from_texts([c.chunk_id for c in CHUNKS], [c.text for c in CHUNKS])
    return HybridRetriever(CHUNKS, emb, store, bm25, candidate_k=4)


def test_tokenize_stems_and_keeps_numbers():
    assert tokenize("The Wages of workers under Section 234") == [
        "wage",
        "worker",
        "section",
        "234",
    ]


def test_bm25_prefers_rare_matching_terms():
    bm = BM25Index.from_texts([c.chunk_id for c in CHUNKS], [c.text for c in CHUNKS])
    assert bm.search("maternity benefit weeks", k=1)[0][0] == "c46"
    assert bm.search("xylophone") == []


def test_bm25_roundtrip(tmp_path):
    bm = BM25Index.from_texts([c.chunk_id for c in CHUNKS], [c.text for c in CHUNKS])
    bm.save(tmp_path / "b.json")
    assert BM25Index.load(tmp_path / "b.json").search("resign notice") == bm.search("resign notice")


def test_rrf_rewards_agreement():
    fused = rrf({"dense": ["a", "b", "c"], "bm25": ["b", "a", "d"]}, k=60)
    assert [c for c, _, _ in fused][:2] in (["a", "b"], ["b", "a"])
    assert fused[-1][0] in ("c", "d")
    scores = {c: s for c, s, _ in fused}
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[0][2].keys() == {"dense", "bm25"}


@pytest.mark.parametrize("mode", ["hybrid", "dense", "bm25"])
def test_modes_find_the_right_section(retriever, mode):
    hits = retriever.retrieve("how many days notice to resign", k=2, mode=mode)
    assert hits[0].chunk.section_id == "27"


def test_explicit_section_reference_is_routed(retriever):
    hits = retriever.retrieve("What does section 234 say?", k=2, mode="dense")
    assert hits[0].chunk.section_id == "234"
    assert "section_ref" in hits[0].ranks


def test_reranker_reorders_but_keeps_named_section(retriever):
    class ReverseReranker:  # prefers whatever was ranked last
        def score(self, q, texts):
            return list(range(len(texts)))

    retriever.reranker = ReverseReranker()
    hits = retriever.retrieve("section 100 working hours", k=4)
    assert hits[0].chunk.section_id == "100"  # routed section survives reranking
    plain = retriever.retrieve("section 100 working hours", k=4, rerank=False)
    reranked_ids = [h.chunk.chunk_id for h in hits]
    assert reranked_ids != [h.chunk.chunk_id for h in plain]  # per-query switch works


def _scoped_retriever():
    """Chapter XV states who it covers in one section; chapter IX has no such section."""
    fund = {
        "chapter": "XV",
        "chapter_title": "Participation of Workers in the Profit of the Companies",
    }
    chapter_xv = [
        _chunk("c234", "234", "Establishment of Participation Fund",
               "Every company to which this Chapter applies shall establish a profit fund."),
        _chunk("c240", "240", "Investment of Participation Fund",
               "The profit fund may be invested by the company."),
        _chunk("c241", "241", "Eligibility to benefits",
               "Workers of the company are eligible for the profit fund."),
        _chunk("c232", "232", "Application of the Chapter",
               "Paid up capital not less than taka 1 crore."),
    ]  # fmt: skip
    chunks = [*CHUNKS[:3], *(c.model_copy(update=fund) for c in chapter_xv)]
    emb = HashingEmbedder()
    store = VectorStore.open(None, "scoped")
    store.build(chunks, emb)
    bm25 = BM25Index.from_texts([c.chunk_id for c in chunks], [c.text for c in chunks])
    return HybridRetriever(chunks, emb, store, bm25, candidate_k=7)


def test_chapter_scope_section_takes_the_last_place():
    r = _scoped_retriever()
    hits = r.retrieve("which company must have a profit fund", k=3, mode="bm25")
    assert hits[0].chunk.chapter == "XV" and len(hits) == 3
    assert hits[-1].chunk.section_id == "232" and "chapter_scope" in hits[-1].ranks


def test_chapter_scope_is_not_added_twice_or_for_other_chapters():
    r = _scoped_retriever()
    ids = [h.chunk.section_id for h in r.retrieve("paid up capital crore", k=3)]
    assert ids[0] == "232" and ids.count("232") == 1
    other = r.retrieve("how many days notice to resign", k=3, mode="bm25")
    assert other[0].chunk.section_id == "27"
    assert all("chapter_scope" not in h.ranks for h in other)


def test_chapter_scope_never_replaces_the_best_hit_or_a_named_section():
    r = _scoped_retriever()
    assert r.retrieve("company profit fund", k=1)[0].chunk.section_id != "232"
    named = r.retrieve("compare section 234 and section 240", k=2)
    assert {h.chunk.section_id for h in named} == {"234", "240"}


def test_answer_maps_citations_and_strips_invented_ones(retriever):
    hits = retriever.retrieve("resign notice", k=2)
    llm = FakeLLM("A permanent worker must give 60 days written notice [1]. See also [7].")
    a = generate_answer("notice to resign?", hits, llm)
    assert a.citations[0].citation == "§27" and a.citations[0].marker == 1
    assert a.invalid_markers == [7] and "[7]" not in a.answer
    assert not a.refused and len(a.contexts) == 2
    assert "[1] §27" in llm.calls[0][1]  # sources are numbered in the prompt


def test_native_gpt_oss_markers_are_normalized(retriever):
    hits = retriever.retrieve("resign notice", k=2)
    a = generate_answer("q", hits, FakeLLM("60 days written notice【1†L1-L3】 and 【2】."))
    assert "【" not in a.answer and "[1]" in a.answer
    assert [c.marker for c in a.citations] == [1, 2]


def test_refusal_is_detected(retriever):
    hits = retriever.retrieve("income tax rate", k=2)
    a = generate_answer("income tax rate?", hits, FakeLLM(REFUSAL))
    assert a.refused and a.citations == [] and a.answer == REFUSAL


def test_no_hits_refuses_without_calling_llm():
    llm = FakeLLM("should not be used")
    assert generate_answer("anything", [], llm).refused and llm.calls == []


def test_prompt_contains_question_and_sources(retriever):
    p = build_user_prompt("Q?", retriever.retrieve("maternity", k=1))
    assert p.startswith("Sources:") and "\n\nQuestion: Q?\n\n" in p


def test_api_ask(retriever):
    pipe = RAGPipeline(retriever, FakeLLM("Eight hours [1]."), top_k=2, mode="hybrid")
    api_module.app.dependency_overrides[api_module.get_pipeline] = lambda: pipe
    client = TestClient(api_module.app)
    assert client.get("/health").json() == {"status": "ok"}
    r = client.post("/ask", json={"question": "daily working hours for adults?"})
    assert r.status_code == 200 and r.json()["citations"][0]["citation"] == "§100"
    assert client.post("/ask", json={"question": "x"}).status_code == 422
    api_module.app.dependency_overrides.clear()


def test_demo_page_and_rate_limit(retriever):
    pipe = RAGPipeline(retriever, FakeLLM("Eight hours [1]."), top_k=2, mode="hybrid")
    api_module.app.dependency_overrides[api_module.get_pipeline] = lambda: pipe
    old = api_module.limiter
    api_module.limiter = api_module.RateLimiter(per_minute=2, per_day=100)
    client = TestClient(api_module.app)
    page = client.get("/")
    assert page.status_code == 200 and "Ask the Labour Act" in page.text
    hdr = {"x-forwarded-for": "203.0.113.7"}
    for _ in range(2):
        assert (
            client.post("/ask", json={"question": "daily hours?"}, headers=hdr).status_code == 200
        )
    r = client.post("/ask", json={"question": "daily hours?"}, headers=hdr)
    assert r.status_code == 429 and "minute" in r.json()["detail"]
    other = {"x-forwarded-for": "198.51.100.9"}  # a different client is not affected
    assert client.post("/ask", json={"question": "daily hours?"}, headers=other).status_code == 200
    api_module.limiter = old
    api_module.app.dependency_overrides.clear()


def test_daily_cap_applies_across_clients():
    t = [0.0]
    lim = api_module.RateLimiter(per_minute=10, per_day=3, clock=lambda: t[0])
    assert [lim.check(c) for c in "abc"] == [None, None, None]
    assert "daily" in lim.check("d")
    t[0] = 86_401
    assert lim.check("d") is None


def test_bold_marks_are_removed_because_the_page_shows_plain_text(retriever):
    hits = retriever.retrieve("notice to resign", k=1)
    a = generate_answer("Q?", hits, FakeLLM("Notice is **60 days** [1]."))
    assert a.answer == "Notice is 60 days [1]." and len(a.citations) == 1


def test_prompt_asks_for_each_situation_and_exclusions(retriever):
    assert "different situations" in SYSTEM_PROMPT
    p = build_user_prompt("Q?", retriever.retrieve("maternity", k=1))
    assert p.index("shall not apply") > p.index("Question: Q?")
