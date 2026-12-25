"""Parse the NIST TN 1467 hydrogenic Bethe logarithms from the PDF.

Reference extractor for the ``nist_bethe_log`` dataset of ``atomx.db``
(see ``scripts_tmp/build_data_db.py``).  Source: Jentschura & Mohr,
"Bethe Logarithms for Rydberg States: Numerical Values for n <= 200"
(NIST Technical Note 1467, 2005), published at
https://qedtheory.org/wp-content/uploads/2021/01/values.pdf

The PDF is kept OUT of the git tree (pre-commit large-file gate); this
script downloads it once into a local cache (override with the
``ATOMX_NIST_PDF`` env var) and verifies the sha256 recorded in the
dataset docstring before parsing.

Parsing: ``pdftotext -layout`` output, three-column continuation table.
Each entry is ``n l ±0.DDD DDD DDD × 10±E`` with a Unicode minus
(U+2212) and exactly nine significant decimals.  The historical importer
reconstructed the scientific string ``±0.De<exp>`` and parsed that with
``float`` — verified bit-identical to the previous hard-coded module for
all 20,100 entries.  (Multiplying float(mantissa) * 10**exp instead
differs in 7,457 entries by 1 ulp and is NOT what was shipped.)

Usage::

    python scripts_tmp/gen_nist_bethe_log.py

Prints the entry count and spot anchors.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

PDF_URL = "https://qedtheory.org/wp-content/uploads/2021/01/values.pdf"
PDF_SHA256 = ("88bc1448d1b5fbca1a1948ce99b89f4e471375a948af13a40bea138751e85114")

DEFAULT_CACHE = Path(__file__).resolve().parent / "sources" / "values.pdf"

_ENTRY = re.compile(
    r"(\d+)\s+(\d+)\s+(\u2212?)\s*0?\.(\s*\d(?:[\d\s]*\d)?)\s*"
    r"\u00d7\s*10(\u2212?\d+)"
)

# Sign is a Unicode minus; exponent digits likewise.  20100 = sum(n, n=1..200).
N_ENTRIES = 20100


def ensure_pdf(cache: Path | None = None) -> Path:
    """Return the verified PDF path, downloading into the cache if needed."""
    env = os.environ.get("ATOMX_NIST_PDF")
    path = Path(env) if env else (cache or DEFAULT_CACHE)
    if not path.is_file():
        import urllib.request

        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(PDF_URL, timeout=120) as r, \
                open(path, "wb") as f:
            f.write(r.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != PDF_SHA256:
        raise ValueError(
            f"sha256 mismatch for {path}: got {digest}, expected {PDF_SHA256}"
            " — refusing to parse an unverified source")
    return path


def parse_nist_bethe_log(pdf_path: Path | None = None) -> dict[int, tuple[float, ...]]:
    """All 20,100 published (n, l) values, keyed by n, tuple over l = 0..n-1."""
    pdf = ensure_pdf(pdf_path) if pdf_path is None else pdf_path
    with tempfile.NamedTemporaryFile(suffix=".txt") as tmp:
        subprocess.run(
            ["pdftotext", "-layout", str(pdf), tmp.name], check=True)
        txt = Path(tmp.name).read_text()
    entries: dict[tuple[int, int], float] = {}
    for m in _ENTRY.finditer(txt):
        n, l, sign, digs, exp = m.groups()
        key = (int(n), int(l))
        if key in entries:
            raise ValueError(f"duplicate entry {key}")
        sci = "%s0.%se%d" % ("-" if sign else "", digs.replace(" ", ""),
                            int(exp.replace("\u2212", "-")))
        entries[key] = float(sci)
    if len(entries) != N_ENTRIES:
        raise ValueError(f"expected {N_ENTRIES} entries, parsed {len(entries)}")
    return {n: tuple(entries[(n, l)] for l in range(n)) for n in range(1, 201)}


def main() -> None:
    d = parse_nist_bethe_log(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
    total = sum(len(v) for v in d.values())
    print(f"{total} entries, n=1..{max(d)}")
    print("anchors:", d[1][0], d[2][1], d[200][199])


if __name__ == "__main__":
    main()
