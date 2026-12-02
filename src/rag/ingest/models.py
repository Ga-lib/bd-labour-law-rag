"""Data models shared by the ingestion pipeline."""

from pydantic import BaseModel, Field


class Section(BaseModel):
    """One legal unit of the Act: a numbered section or a Schedule."""

    section_id: str  # "27", "3A", or "Schedule 1"
    title: str
    chapter: str | None = None  # "IX"
    chapter_title: str | None = None  # "WORKING HOURS AND LEAVE"
    text: str  # body text without the heading line
    page_start: int
    page_end: int


class Chunk(BaseModel):
    """A retrievable unit. `text` is what gets embedded and indexed."""

    chunk_id: str
    section_id: str
    section_title: str
    chapter: str | None = None
    chapter_title: str | None = None
    subsections: list[str] = Field(default_factory=list)  # ["1", "2"] if split by sub-section
    citation: str  # human-readable reference, e.g. "§27(1)-(3)"
    text: str  # contextual header + body (embedded)
    body: str  # body only (shown to the LLM / user)
    page_start: int
    page_end: int
    strategy: str  # "structure" or "fixed"
    # Every section whose text appears in this chunk. Equals [section_id] for structure
    # chunks; a fixed window can straddle several. Evaluation matches on this field so
    # the baseline gets credit for any section it actually contains.
    covered_sections: list[str] = Field(default_factory=list)

    @property
    def n_words(self) -> int:
        return len(self.text.split())
