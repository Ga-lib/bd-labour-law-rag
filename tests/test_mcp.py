"""MCP server tests. Offline: hashing embedder, in-memory index, the SDK's own client."""

import anyio
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from mcp import Client
from test_retrieval import CHUNKS

from rag.api.mcp_http import MAX_BODY_BYTES, mcp_route
from rag.index.bm25 import BM25Index
from rag.index.embed import HashingEmbedder
from rag.index.store import VectorStore
from rag.ingest.models import Section
from rag.mcp_server import build_server
from rag.retrieve.hybrid import HybridRetriever
from rag.tools import LawTools, normalize_number


def _tools() -> LawTools:
    emb = HashingEmbedder()
    store = VectorStore.open(None, "mcp-test")
    store.build(CHUNKS, emb)
    bm25 = BM25Index.from_texts([c.chunk_id for c in CHUNKS], [c.text for c in CHUNKS])
    sections = [
        Section(
            section_id=c.section_id, title=c.section_title, text=c.body, page_start=1, page_end=2
        )  # fmt: skip
        for c in CHUNKS
    ]
    return LawTools(HybridRetriever(CHUNKS, emb, store, bm25), sections, top_k=2)


def _call(name: str, args: dict):
    async def run():
        async with Client(build_server(_tools)) as client:
            return await client.call_tool(name, args)

    return anyio.run(run)


def test_lists_exactly_the_two_tools():
    async def run():
        async with Client(build_server(_tools)) as client:
            return (await client.list_tools()).tools

    assert sorted(t.name for t in anyio.run(run)) == ["get_section", "search_labour_law"]


def test_search_returns_section_numbers_and_source_text():
    r = _call("search_labour_law", {"query": "maternity benefit after delivery"})
    top = r.structured_content["results"][0]
    assert top["section"] == "46"
    assert "eight weeks" in top["text"]


def test_get_section_returns_full_text():
    r = _call("get_section", {"number": "§27"})
    assert r.structured_content["section"] == "27"
    assert r.structured_content["pages"] == "1-2"
    assert "60 days notice" in r.structured_content["text"]


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("get_section", {"number": "999"}),
        ("get_section", {"number": "../../etc/passwd"}),
        ("search_labour_law", {"query": "x" * 501}),
        ("search_labour_law", {"query": "a"}),
    ],
)
def test_bad_input_is_a_tool_error(name, args):
    assert _call(name, args).is_error


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("27", "27"),
        (" Section 3a ", "3A"),
        ("§ 234", "234"),
        ("schedule 1", "Schedule 1"),
        ("27; drop", None),
        ("", None),
    ],  # fmt: skip
)
def test_normalize_number(given, expected):
    assert normalize_number(given) == expected


def _http(check=lambda _: None, hostname=None):
    server = build_server(_tools)
    route = mcp_route(server, hostname, check, lambda _: "client")

    async def lifespan(_):
        async with server.session_manager.run():
            yield

    app = FastAPI(lifespan=lifespan)
    app.router.routes.append(route)
    return TestClient(app, base_url="http://localhost:8000")


LIST = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
HEADERS = {"accept": "application/json, text/event-stream"}


def test_http_serves_tools():
    with _http() as c:
        r = c.post("/mcp", json=LIST, headers=HEADERS)
    assert r.status_code == 200
    assert "search_labour_law" in r.text


def test_http_rate_limit():
    with _http(check=lambda _: "slow down") as c:
        r = c.post("/mcp", json=LIST, headers=HEADERS)
    assert r.status_code == 429


def test_http_rejects_large_bodies():
    with _http() as c:
        r = c.post("/mcp", content=b"x" * (MAX_BODY_BYTES + 1),
                   headers={**HEADERS, "content-type": "application/json"})  # fmt: skip
    assert r.status_code == 413


def test_http_checks_the_host_header():
    with _http(hostname="law.example.com") as c:
        ok = c.post("/mcp", json=LIST, headers={**HEADERS, "host": "law.example.com"})
        bad = c.post("/mcp", json=LIST, headers={**HEADERS, "host": "evil.example.com"})
    assert ok.status_code == 200
    assert bad.status_code == 421
