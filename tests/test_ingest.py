"""Ingestion tests.

Synthetic text reproduces the real PDF's tricky layouts, so these run in CI
without the (gitignored) source PDF. One extra test checks the real PDF when present.
"""

import re
from pathlib import Path

import pytest

from rag.ingest.chunk import fixed_chunks, structure_chunks
from rag.ingest.parse import PagedText, clean_page, parse_sections

SAMPLE = """CHAPTER I
PRELIMINARY

1. Short title.- (1) This Act may be called the Sample Act.
(2) It shall come into force at once.
2. Definitions.- In this Act,-
(1) "worker" means a person employed for wages;
(2) "wages" means all remuneration, and the total shall not exceed
20.

3. Calculation of "1 (one) year" and "wages" in certain
cases.- A worker who worked 240 days is deemed to have worked one year.
CHAPTER XIV
SETTLEMENT OF DISPUTE, LABOUR COURT, LABOUR APPELLATE
TRIBUNAL, LEGAL PROCEEDINGS, ETC.

4.
Special
provisions
for
seasonal
work.- The Government may make special provisions.
5 Costs of the case.- All costs shall be at the discretion of the Court.
5A. Inserted section.- Text of an inserted section; see section 3. of this Act.
THE SCHEDULES
THE FIRST SCHEDULE
LIST OF INJURIES
Loss of both hands 100
"""


def _parse(text: str = SAMPLE):
    return parse_sections(PagedText(text, [0]))


def test_clean_page_strips_running_header_and_page_number():
    raw = "Bangladesh Labour Act, 2006 \n41 \n \n85. Powers.- textmore"
    assert clean_page(raw) == "85. Powers.- text-more"


def test_all_sections_found_in_order():
    ids = [s.section_id for s in _parse()]
    assert ids == ["1", "2", "3", "4", "5", "5A", "Schedule 1"]


def test_wrapped_and_word_per_line_titles():
    secs = {s.section_id: s for s in _parse()}
    assert secs["3"].title == 'Calculation of "1 (one) year" and "wages" in certain cases'
    assert secs["4"].title == "Special provisions for seasonal work"


def test_sentence_ending_in_number_is_not_a_heading():
    # "...shall not exceed\n20.\n\n3. Calculation" must not create a section "20".
    secs = {s.section_id: s for s in _parse()}
    assert "20" not in secs
    assert secs["2"].text.rstrip().endswith("20.")


def test_heading_without_dot_after_number():
    secs = {s.section_id: s for s in _parse()}
    assert secs["5"].title == "Costs of the case"


def test_chapters_with_multiline_titles():
    secs = {s.section_id: s for s in _parse()}
    assert secs["1"].chapter == "I" and secs["1"].chapter_title == "Preliminary"
    assert secs["4"].chapter == "XIV"
    assert secs["4"].chapter_title == (
        "Settlement of Dispute, Labour Court, Labour Appellate Tribunal, Legal Proceedings, etc."
    )
    # chapter heading text must not leak into the previous section's body
    assert "CHAPTER" not in secs["3"].text


def test_structure_chunks_split_on_subsections_with_citations():
    chunks = structure_chunks(_parse(), max_words=12)
    two = [c for c in chunks if c.section_id == "2"]
    # The short preamble packs together with clause (1); clause (2) gets its own chunk.
    assert [c.citation for c in two] == ["§2(1)", "§2(2)"]
    assert two[0].body.startswith("In this Act,-")
    header = "Bangladesh Labour Act, 2006 | Chapter I: Preliminary | Section 2. Definitions"
    assert all(c.text.startswith(header) for c in two)
    short = next(c for c in chunks if c.section_id == "1")
    assert short.citation == "§1(1)"


def test_small_sections_are_single_chunks():
    chunks = structure_chunks(_parse(), max_words=300)
    assert sorted({c.section_id for c in chunks}) == sorted({s.section_id for s in _parse()})
    assert len(chunks) == len(_parse()) + 1  # s.2 (Definitions) is split per clause
    assert next(c for c in chunks if c.section_id == "Schedule 1").citation == "Schedule 1"


def test_fixed_chunks_overlap_and_cover_all_words():
    secs = _parse()
    total = sum(len(s.text.split()) for s in secs)
    chunks = fixed_chunks(secs, size=20, overlap=5)
    assert all(len(c.body.split()) <= 20 for c in chunks)
    assert chunks[0].body.split()[-5:] == chunks[1].body.split()[:5]
    assert len(chunks[0].covered_sections) > 1  # a 20-word window straddles sections
    assert chunks[0].covered_sections[0] == chunks[0].section_id
    covered = len(chunks[0].body.split()) + sum(len(c.body.split()) - 5 for c in chunks[1:])
    assert covered == total


REAL_PDF = Path("data/raw/bangladesh_labour_act_2006.pdf")


@pytest.mark.skipif(not REAL_PDF.exists(), reason="source PDF not present (gitignored)")
def test_real_pdf_coverage():
    from rag.ingest.parse import load_pdf

    secs = parse_sections(load_pdf(REAL_PDF))
    nums = {int(re.match(r"\d+", s.section_id).group()) for s in secs if s.section_id[0].isdigit()}
    repealed = set(range(253, 263))  # Chapter XVI, repealed
    assert set(range(1, 355)) - nums == repealed
    assert len({s.chapter for s in secs if s.chapter}) == 21
    assert sum(s.section_id.startswith("Schedule") for s in secs) == 5
    s100 = next(s for s in secs if s.section_id == "100")
    assert s100.title == "Daily working hour" and s100.chapter == "IX" and s100.page_start == 46


def test_definitions_get_one_chunk_per_clause():
    chunks = structure_chunks(_parse(), max_words=300)  # budget would fit all of s.2 in one
    two = [c for c in chunks if c.section_id == "2"]
    assert [c.citation for c in two] == ["§2(1)", "§2(2)"]
    assert two[0].body.startswith("In this Act,-")  # preamble stays with clause (1)
    assert all(len(c.subsections) == 1 for c in two)
