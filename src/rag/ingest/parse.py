"""Parse the Act PDF into structured sections.

Pipeline: PDF -> page texts -> cleaned text with page offsets -> Section objects.

The Act has a reliable layout we exploit instead of treating it as plain text:
  CHAPTER IX                      <- chapter number
  WORKING HOURS AND LEAVE         <- chapter title
  100. Daily hours.- No adult ... <- section heading: "<num>. <title>.-"
Headings often wrap onto a second line, so we match across line breaks.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass
from pathlib import Path

from rag.ingest.models import Section

RUNNING_HEADER = "Bangladesh Labour Act, 2006"

# "<num>. <title>.-" where the title may wrap lines (sometimes one word per line).
# A few headings omit the full stop after the number ("221 Costs of ..."), so the
# dot is optional only when a capital letter follows. Dashes vary (-, –, —).
SECTION_HEAD = re.compile(
    r"^(?P<num>\d{1,3}[A-Z]{0,2})(?:\.\s+|[ \t]+(?=[A-Z]))"
    # Title: starts with a letter, never crosses a blank line (a sentence ending in
    # "...exceeds 20." must not swallow the next real heading).
    r"(?P<title>(?=[A-Za-z])(?:(?!\.\s*[-–—]|\n\s*\n).){1,300}?)\.\s*[-–—]+[ \t]*",
    re.MULTILINE | re.DOTALL,
)
# A real heading never jumps far ahead of the previous one (largest real gap: the
# repealed Chapter XVI, 250 -> 263A). This stops one false match from blocking the rest.
MAX_SECTION_JUMP = 20
CHAPTER_HEAD = re.compile(
    r"^CHAPTER\s+(?P<num>[IVXL]+A?)[ \t]*\n(?P<title>(?:[^\n]+\n)+?)\s*\n", re.MULTILINE
)
# Private-use glyphs the PDF font maps to dashes.
GLYPH_FIXES = {"": "-"}
SMALL_WORDS = {"of", "and", "the", "in", "to", "for", "as", "or", "etc.", "on", "by"}
SCHEDULES_START = re.compile(r"^THE SCHEDULES\s*$", re.MULTILINE)
SCHEDULE_HEAD = re.compile(
    r"^THE (?P<ord>FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH)\s+SCHEDULE\s*$", re.MULTILINE
)
ORDINALS = {"FIRST": 1, "SECOND": 2, "THIRD": 3, "FOURTH": 4, "FIFTH": 5, "SIXTH": 6, "SEVENTH": 7}


@dataclass
class PagedText:
    """Full document text plus the character offset where each page starts."""

    text: str
    page_offsets: list[int]

    def page_at(self, offset: int) -> int:
        """1-based page number for a character offset."""
        return bisect.bisect_right(self.page_offsets, offset)


def clean_page(raw: str) -> str:
    """Remove the running header and page number; normalise whitespace per line."""
    lines = [ln.rstrip() for ln in raw.splitlines()]
    if lines and lines[0].strip() == RUNNING_HEADER:
        lines = lines[1:]
        if lines and lines[0].strip().isdigit():  # page number under the header
            lines = lines[1:]
    lines = [ln.strip() for ln in lines]
    text = "\n".join(lines)
    for bad, good in GLYPH_FIXES.items():
        text = text.replace(bad, good)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def load_pdf(path: str | Path) -> PagedText:
    import pymupdf  # imported lazily so tests on plain text don't need it

    parts: list[str] = []
    offsets: list[int] = []
    pos = 0
    with pymupdf.open(path) as doc:
        for page in doc:
            cleaned = clean_page(page.get_text()) + "\n"
            offsets.append(pos)
            parts.append(cleaned)
            pos += len(cleaned)
    return PagedText("".join(parts), offsets)


def _num_key(num: str) -> tuple[int, str]:
    m = re.match(r"(\d+)([A-Z]*)", num)
    assert m
    return int(m.group(1)), m.group(2)


def _one_line(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _title_case(s: str) -> str:
    """'WORKING HOUR AND LEAVE' -> 'Working Hour and Leave'."""
    words = _one_line(s).lower().split()
    return " ".join(
        w if i and w in SMALL_WORDS else w[:1].upper() + w[1:] for i, w in enumerate(words)
    )


def parse_sections(doc: PagedText) -> list[Section]:
    text = doc.text
    sched_m = SCHEDULES_START.search(text)
    body_end = sched_m.start() if sched_m else len(text)

    # 1. Section headings, kept only if numbering strictly increases.
    #    This rejects cross-references that happen to start a line ("35. ...").
    heads: list[re.Match[str]] = []
    for m in SECTION_HEAD.finditer(text, 0, body_end):
        key = _num_key(m.group("num"))
        prev = _num_key(heads[-1].group("num")) if heads else (0, "")
        if key > prev and key[0] - prev[0] <= MAX_SECTION_JUMP:
            heads.append(m)

    chapters = [m for m in CHAPTER_HEAD.finditer(text, 0, body_end)]
    chapter_starts = [m.start() for m in chapters]

    # Any section body stops at the next section, chapter heading, or the schedules.
    stops = sorted({h.start() for h in heads} | set(chapter_starts) | {body_end})

    sections: list[Section] = []
    for h in heads:
        end = stops[bisect.bisect_right(stops, h.start())]
        ci = bisect.bisect_right(chapter_starts, h.start()) - 1
        ch = chapters[ci] if ci >= 0 else None
        sections.append(
            Section(
                section_id=h.group("num"),
                title=_one_line(h.group("title")),
                chapter=ch.group("num") if ch else None,
                chapter_title=_title_case(ch.group("title")) if ch else None,
                text=text[h.end() : end].strip(),
                page_start=doc.page_at(h.start()),
                page_end=doc.page_at(max(h.start(), end - 1)),
            )
        )

    # 2. Schedules (appendix tables) become their own units.
    if sched_m:
        sheads = list(SCHEDULE_HEAD.finditer(text, sched_m.start()))
        for i, s in enumerate(sheads):
            end = sheads[i + 1].start() if i + 1 < len(sheads) else len(text)
            n = ORDINALS[s.group("ord")]
            sections.append(
                Section(
                    section_id=f"Schedule {n}",
                    title=f"The {s.group('ord').title()} Schedule",
                    chapter=None,
                    chapter_title="Schedules",
                    text=text[s.end() : end].strip(),
                    page_start=doc.page_at(s.start()),
                    page_end=doc.page_at(end - 1),
                )
            )
    return sections
