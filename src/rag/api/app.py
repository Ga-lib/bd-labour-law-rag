"""HTTP API and demo page.  Run: uv run uvicorn rag.api.app:app --reload

Public-demo protections: the demo spends the owner's free-tier LLM quota, so requests
are rate-limited per client and per day, questions are length-capped, and one request
runs at a time (the embedded vector store and reranker are not built for concurrency).
"""

from __future__ import annotations

import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from rag.api.mcp_http import mcp_route
from rag.config import get_settings
from rag.generate.answer import Answer
from rag.mcp_server import build_server
from rag.pipeline import RAGPipeline
from rag.tools import LawTools

STATIC = Path(__file__).parent / "static"
_LOCK = threading.Lock()
_BUILD_LOCK = threading.Lock()


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class RateLimiter:
    """Sliding windows: at most `per_minute` per client and `per_day` in total."""

    def __init__(self, per_minute: int = 6, per_day: int = 300, clock=time.monotonic):
        self.per_minute, self.per_day, self.clock = per_minute, per_day, clock
        self.clients: dict[str, deque[float]] = {}
        self.all: deque[float] = deque()
        self.lock = threading.Lock()

    def check(self, client: str) -> str | None:
        """Record the request and return None, or return why it is refused."""
        now = self.clock()
        with self.lock:
            while self.all and now - self.all[0] >= 86_400:
                self.all.popleft()
            q = self.clients.setdefault(client, deque())
            while q and now - q[0] >= 60:
                q.popleft()
            if len(self.all) >= self.per_day:
                return "The demo has reached its daily question limit. Please try tomorrow."
            if len(q) >= self.per_minute:
                return "Too many questions in a minute. Please wait a moment."
            q.append(now)
            self.all.append(now)
            return None


limiter = RateLimiter()


@lru_cache
def _build_pipeline() -> RAGPipeline:
    # Without a key there is no /ask, but the MCP lookups still work.
    return RAGPipeline.from_settings(with_llm=get_settings().groq_api_key is not None)


def get_pipeline() -> RAGPipeline:  # loaded once, on first request
    with _BUILD_LOCK:  # the embedded index can only be opened once
        return _build_pipeline()


@lru_cache
def _law_tools() -> LawTools:
    return LawTools.from_pipeline(get_pipeline())


def _client_id(request: Request) -> str:
    # Behind the Hugging Face proxy the client address arrives in X-Forwarded-For.
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() or (request.client.host if request.client else "unknown")


# MCP lookups cost CPU but no LLM quota, so they have their own, looser limits.
mcp_limiter = RateLimiter(per_minute=30, per_day=2000)
mcp_server = build_server(_law_tools, _LOCK)


@asynccontextmanager
async def lifespan(_: FastAPI):
    async with mcp_server.session_manager.run():
        yield


app = FastAPI(
    title="bd-labour-law-rag",
    description="Cited answers from the Bangladesh Labour Act, 2006 (as amended up to 2018).",
    version="0.1.0",
    lifespan=lifespan,
)
app.router.routes.append(
    mcp_route(mcp_server, get_settings().render_external_hostname, mcp_limiter.check, _client_id)
)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def demo() -> str:
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=Answer)
def ask(
    req: AskRequest,
    request: Request,
    pipe: Annotated[RAGPipeline, Depends(get_pipeline)],
) -> Answer:
    if reason := limiter.check(_client_id(request)):
        raise HTTPException(status_code=429, detail=reason)
    with _LOCK:
        return pipe.ask(req.question)
