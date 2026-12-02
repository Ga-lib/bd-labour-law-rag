"""CLI: python -m rag.ingest [--pdf PATH]

Parses the Act, writes sections + both chunk sets to data/processed/, prints stats.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from rag.config import get_settings
from rag.ingest.chunk import fixed_chunks, structure_chunks
from rag.ingest.parse import load_pdf, parse_sections

DEFAULT_PDF = "bangladesh_labour_act_2006.pdf"


def _write_jsonl(path: Path, rows: list) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r.model_dump(), ensure_ascii=False) + "\n")


def _stats(name: str, chunks: list) -> str:
    sizes = [c.n_words for c in chunks]
    return (
        f"{name:<10} chunks={len(chunks):>4}  words: "
        f"median={statistics.median(sizes):.0f} max={max(sizes)} min={min(sizes)}"
    )


def main() -> None:
    s = get_settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", type=Path, default=s.raw_data_dir / DEFAULT_PDF)
    args = ap.parse_args()

    doc = load_pdf(args.pdf)
    sections = parse_sections(doc)
    struct = structure_chunks(sections)
    fixed = fixed_chunks(sections)

    out = s.processed_data_dir
    out.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out / "sections.jsonl", sections)
    _write_jsonl(out / "chunks_structure.jsonl", struct)
    _write_jsonl(out / "chunks_fixed.jsonl", fixed)

    n_sec = sum(not x.section_id.startswith("Schedule") for x in sections)
    chapters = {x.chapter for x in sections if x.chapter}
    print(
        f"pages={len(doc.page_offsets)} chapters={len(chapters)} sections={n_sec} "
        f"schedules={len(sections) - n_sec}"
    )
    print(_stats("structure", struct))
    print(_stats("fixed", fixed))
    print(f"wrote -> {out}/")


if __name__ == "__main__":
    main()
