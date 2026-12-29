"""The two read-only lookups exposed over MCP: search the Act, or read one section.

Neither calls the LLM. They return the Act's own text so the calling model can quote it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel

from rag.config import Settings, get_settings
from rag.ingest.models import Section
from rag.pipeline import RAGPipeline
from rag.retrieve.hybrid import HybridRetriever, Mode

SOURCE = "Bangladesh Labour Act, 2006 (English, as amended up to 2018). Not legal advice."

_NUMBER = re.compile(r"(?:section\s*|sec\.\s*|§\s*)?(\d{1,3}[A-Z]{0,2})", re.IGNORECASE)
_SCHEDULE = re.compile(r"schedule\s*(\d)", re.IGNORECASE)


class Passage(BaseModel):
    section: str  # "108" or "Schedule 1"
    title: str
    citation: str  # "§27(1)-(3A)"
    pages: str
    text: str


class SearchResult(BaseModel):
    source: str
    results: list[Passage]


class SectionResult(Passage):
    source: str
    chapter: str | None


def _pages(start: int, end: int) -> str:
    return str(start) if start == end else f"{start}-{end}"


def normalize_number(number: str) -> str | None:
    """'§ 27' -> '27', 'schedule 1' -> 'Schedule 1'; None if it is not a section reference."""
    s = number.strip()
    if m := _SCHEDULE.fullmatch(s):
        return f"Schedule {m.group(1)}"
    if m := _NUMBER.fullmatch(s):
        return m.group(1).upper()
    return None


def load_sections(path: Path) -> list[Section]:
    with path.open(encoding="utf-8") as f:
        return [Section(**json.loads(line)) for line in f]


class LawTools:
    def __init__(
        self,
        retriever: HybridRetriever,
        sections: list[Section],
        top_k: int = 5,
        mode: Mode = "hybrid",
    ):
        self.retriever, self.top_k, self.mode = retriever, top_k, mode
        self.sections = {s.section_id: s for s in sections}

    @classmethod
    def from_pipeline(cls, pipe: RAGPipeline, s: Settings | None = None) -> LawTools:
        s = s or get_settings()
        sections = load_sections(s.processed_data_dir / "sections.jsonl")
        return cls(pipe.retriever, sections, pipe.top_k, pipe.mode)

    def search(self, query: str) -> SearchResult:
        hits = self.retriever.retrieve(query, self.top_k, self.mode)
        return SearchResult(
            source=SOURCE,
            results=[
                Passage(
                    section=h.chunk.section_id,
                    title=h.chunk.section_title,
                    citation=h.chunk.citation,
                    pages=_pages(h.chunk.page_start, h.chunk.page_end),
                    text=h.chunk.body,
                )
                for h in hits
            ],
        )

    def section(self, number: str) -> SectionResult | None:
        key = normalize_number(number)
        sec = self.sections.get(key) if key else None
        if sec is None:
            return None
        schedule = sec.section_id.startswith("Schedule")
        return SectionResult(
            source=SOURCE,
            section=sec.section_id,
            title=sec.title,
            chapter=sec.chapter,
            citation=sec.section_id if schedule else f"§{sec.section_id}",
            pages=_pages(sec.page_start, sec.page_end),
            text=sec.text,
        )
