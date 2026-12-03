"""Chunking strategies.

structure_chunks  (default) - one chunk per section; long sections are split at
                   sub-section boundaries "(1)", "(2)" ... and packed up to a word
                   budget. Every chunk gets a contextual header (Act, chapter,
                   section) so the embedding knows where the text lives.
fixed_chunks      (baseline) - fixed-size word windows with overlap, ignoring
                   structure. Kept so evaluation can show what structure buys us.
"""

from __future__ import annotations

import re

from rag.ingest.models import Chunk, Section

# "(1)" / "(45A)" at the start of a line = a sub-section (or a definition clause in s.2).
SUBSECTION = re.compile(r"^\((?P<n>\d{1,3}[A-Z]{0,2})\)", re.MULTILINE)

DEFAULT_MAX_WORDS = 300  # ~400 tokens: fits bge-small's 512-token limit with the header
FIXED_SIZE = 250
FIXED_OVERLAP = 50  # also used when windowing an oversized sub-section


def _header(sec: Section) -> str:
    parts = ["Bangladesh Labour Act, 2006"]
    if sec.chapter:
        parts.append(f"Chapter {sec.chapter}: {sec.chapter_title}")
    label = sec.section_id if sec.section_id.startswith("Schedule") else f"Section {sec.section_id}"
    parts.append(f"{label}. {sec.title}")
    return " | ".join(parts)


def _cite(sec: Section, subs: list[str]) -> str:
    if sec.section_id.startswith("Schedule"):
        return sec.section_id
    if not subs:
        return f"§{sec.section_id}"
    if len(subs) == 1:
        return f"§{sec.section_id}({subs[0]})"
    return f"§{sec.section_id}({subs[0]})-({subs[-1]})"


def _split_subsections(body: str) -> list[tuple[str | None, str]]:
    """Return [(subsection_number or None for preamble, text), ...]."""
    marks = list(SUBSECTION.finditer(body))
    if not marks:
        return [(None, body)]
    pieces: list[tuple[str | None, str]] = []
    if marks[0].start() > 0 and body[: marks[0].start()].strip():
        pieces.append((None, body[: marks[0].start()].strip()))
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(body)
        pieces.append((m.group("n"), body[m.start() : end].strip()))
    return pieces


def _word_windows(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    if len(words) <= size:
        return [text]
    step = size - overlap
    return [" ".join(words[i : i + size]) for i in range(0, max(len(words) - overlap, 1), step)]


def _make(sec: Section, idx: int, subs: list[str], body: str, strategy: str) -> Chunk:
    header = _header(sec)
    slug = sec.section_id.replace(" ", "").lower()
    return Chunk(
        chunk_id=f"{strategy[0]}-{slug}-{idx}",
        section_id=sec.section_id,
        section_title=sec.title,
        chapter=sec.chapter,
        chapter_title=sec.chapter_title,
        subsections=subs,
        citation=_cite(sec, subs),
        text=f"{header}\n{body}",
        body=body,
        page_start=sec.page_start,
        page_end=sec.page_end,
        strategy=strategy,
        covered_sections=[sec.section_id],
    )


def _is_lookup(sec: Section) -> bool:
    """Definitions sections are lookup tables, not prose: each clause defines a different
    term, so packing several into one chunk dilutes every one of them in the embedding."""
    return sec.title.lower().startswith("definition")


def structure_chunks(sections: list[Section], max_words: int = DEFAULT_MAX_WORDS) -> list[Chunk]:
    chunks: list[Chunk] = []
    for sec in sections:
        if _is_lookup(sec):
            # One chunk per definition (a preamble before clause (1) rides with clause (1)).
            pieces = _split_subsections(sec.text)
            if len(pieces) > 1 and pieces[0][0] is None:
                pieces = [(pieces[1][0], pieces[0][1] + "\n" + pieces[1][1]), *pieces[2:]]
            for idx, (num, body) in enumerate(pieces):
                chunks.append(_make(sec, idx, [num] if num else [], body, "structure"))
            continue
        if len(sec.text.split()) <= max_words:
            chunks.append(_make(sec, 0, [], sec.text, "structure"))
            continue

        for idx, (subs, body) in enumerate(_pack(_split_subsections(sec.text), max_words)):
            chunks.append(_make(sec, idx, subs, body, "structure"))
    return chunks


def _pack(pieces: list[tuple[str | None, str]], max_words: int) -> list[tuple[list[str], str]]:
    """Greedily pack whole sub-sections into groups of <= max_words.

    A sub-section longer than the budget is cut into overlapping word windows on its own.
    """
    groups: list[tuple[list[str], str]] = []
    subs: list[str] = []
    texts: list[str] = []
    words = 0
    for num, piece in pieces:
        n = len(piece.split())
        if texts and words + n > max_words:
            groups.append((subs, "\n".join(texts)))
            subs, texts, words = [], [], 0
        if n > max_words:
            groups.extend(
                ([num] if num else [], w) for w in _word_windows(piece, max_words, FIXED_OVERLAP)
            )
            continue
        if num:
            subs.append(num)
        texts.append(piece)
        words += n
    if texts:
        groups.append((subs, "\n".join(texts)))
    return groups


def fixed_chunks(
    sections: list[Section], size: int = FIXED_SIZE, overlap: int = FIXED_OVERLAP
) -> list[Chunk]:
    """Baseline: concatenate everything and cut fixed word windows.

    Each window is attributed to the section it starts in, which is exactly the
    weakness we want evaluation to expose (windows straddle sections).
    """
    words: list[str] = []
    owner: list[int] = []
    for i, sec in enumerate(sections):
        w = sec.text.split()
        words.extend(w)
        owner.extend([i] * len(w))
    chunks: list[Chunk] = []
    step = size - overlap
    for k, start in enumerate(range(0, len(words), step)):
        sec = sections[owner[start]]
        body = " ".join(words[start : start + size])
        covered = list(dict.fromkeys(sections[i].section_id for i in owner[start : start + size]))
        c = _make(sec, k, [], body, "fixed")
        update = {"text": body, "chunk_id": f"f-{k}", "covered_sections": covered}
        chunks.append(c.model_copy(update=update))
        if start + size >= len(words):
            break
    return chunks
