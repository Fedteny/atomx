"""Fit coefficients for the Flambaum–Ginges local radiative potential.

LAZY SHIM over :mod:`atomx.data.db` — the values live in
``atomx/data/atomx.db`` (written by ``scripts_tmp/build_data_db.py``,
dataset ``scalars``; they are literature transcriptions of
Phys. Rev. A 72, 052115 (2005) with no machine-readable source, so the
generator carries the transcription and the DB is authoritative).  The
module-level names below are materialised on first access; importers
keep working unchanged.

Citation
--------
V. V. Flambaum and J. S. Ginges, "The radiative potential method for
calculations of QED radiative corrections to energy levels and
electromagnetic amplitudes in many-electron atoms", Phys. Rev. A 72,
052115 (2005); arXiv:physics/0507067.

Equation references in the attribute docstrings follow the arXiv
preprint numbering.
"""

from __future__ import annotations

from atomx.data import db

CITATION = "Flambaum & Ginges, Phys. Rev. A 72, 052115 (2005)."

_NAMES = (
    "B_LOW_FREQ_CONST", "B_LOW_FREQ_LINEAR", "A_HIGH_FREQ_COEFFS",
    "A_HIGH_FREQ_Z_REF", "A_CUTOFF_COEFF", "WK_LEADING", "WK_DENOM_SCALE",
)


def _materialise(name: str):
    s = db.load_scalars()
    if name == "B_LOW_FREQ_CONST":
        return s["fg.B_LOW_FREQ_CONST"]          # FG eq. 9, B0
    if name == "B_LOW_FREQ_LINEAR":
        return s["fg.B_LOW_FREQ_LINEAR"]         # FG eq. 9, B1
    if name == "A_HIGH_FREQ_COEFFS":
        return (s["fg.A_HIGH_FREQ_COEFFS.0"],    # a0
                s["fg.A_HIGH_FREQ_COEFFS.1"],    # a2
                s["fg.A_HIGH_FREQ_COEFFS.2"],    # a3
                s["fg.A_HIGH_FREQ_COEFFS.3"])    # a4
    if name == "A_HIGH_FREQ_Z_REF":
        return int(s["fg.A_HIGH_FREQ_Z_REF"])    # x = (Z - 80) α
    if name == "A_CUTOFF_COEFF":
        return s["fg.A_CUTOFF_COEFF"]            # 0.07 Z² α³ cutoff
    if name == "WK_LEADING":
        return s["fg.WK_LEADING"]                # eq. 12, V_WK ∝ 0.092 Z²α²
    if name == "WK_DENOM_SCALE":
        return s["fg.WK_DENOM_SCALE"]            # (1 + (1.62 c r)⁴)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __getattr__(name):
    if name in _NAMES:
        return _materialise(name)
    if name == "TABLE":
        return {n: _materialise(n) for n in _NAMES}
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
