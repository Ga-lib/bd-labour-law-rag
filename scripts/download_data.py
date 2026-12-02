"""Download the source PDF and verify its SHA-256, so every run uses the identical file.

Usage: python scripts/download_data.py
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://cdn2.ogrlegal.com/files/labour/act/Bangladesh-Labour-Act-2006_English-Upto-2018.pdf"
# Two byte-different builds of the same 2018 edition circulate: the URL above currently
# serves the first; the second is a copy downloaded earlier on a phone browser. Both are
# checked in CI by tests/test_ingest.py::test_real_pdf_coverage (same sections/pages).
KNOWN_SHA256 = {
    "e3e6c8d72f1436e44db4338fa8f8b5fd9adce5fdeed9a5b826b498d1656ad327",  # served by URL
    "36ff22c5804b228f643655e45f2d03ed1cfe7a74095574d3aec2ace4245f0b18",  # earlier copy
}
DEST = Path("data/raw/bangladesh_labour_act_2006.pdf")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if DEST.exists() and sha256(DEST) in KNOWN_SHA256:
        print(f"ok: {DEST} already present")
        return
    DEST.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "bd-labour-law-rag/0.1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        ctype = r.headers.get("Content-Type", "?")
        DEST.write_bytes(r.read())
    got = sha256(DEST)
    if got not in KNOWN_SHA256:
        data = DEST.read_bytes()
        DEST.unlink()
        sys.exit(
            f"checksum mismatch: expected one of {sorted(KNOWN_SHA256)}, got {got}\n"
            f"  content-type={ctype} size={len(data):,} bytes head={data[:16]!r}\n"
            f"  (a non-PDF head usually means the host served a bot-check page)"
        )
    print(f"downloaded {DEST} ({DEST.stat().st_size:,} bytes), checksum ok")


if __name__ == "__main__":
    main()
