"""HTTP API.  Run: uv run uvicorn rag.api.app:app --reload"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from rag.generate.answer import Answer
from rag.pipeline import RAGPipeline

app = FastAPI(
    title="bd-labour-law-rag",
    description="Cited answers from the Bangladesh Labour Act, 2006 (as amended up to 2018).",
    version="0.1.0",
)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


@lru_cache
def get_pipeline() -> RAGPipeline:  # loaded once, on first request
    return RAGPipeline.from_settings()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=Answer)
def ask(req: AskRequest, pipe: Annotated[RAGPipeline, Depends(get_pipeline)]) -> Answer:
    return pipe.ask(req.question)
