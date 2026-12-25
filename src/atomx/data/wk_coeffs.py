"""FMN (1990) Wichmann–Kroll coefficient tables — LAZY SHIM.

The tabulated values live in ``atomx/data/atomx.db`` (parsed from the
QEDMOD v7 source ``f/potgen/wk.f`` by ``scripts_tmp/build_data_db.py``;
see the ``meta`` table for the source sha256).  Module-level names
(``P``, ``Q``, ``F``, ``A``, ``S``) are materialised from the DB on
first access, matching the previous generated-module layout:

* ``P`` — tuple of 36 floats (Fortran ``p(0:35)``).
* ``Q`` — tuple of 16 floats (Fortran ``q(0:15)``).
* ``F`` — 15x5 list, ``F[m-1][n-1]`` = Fortran ``f(m, n)``.
* ``A`` — 4x8x4 list, ``A[i-1][m][n-1]`` = Fortran ``a(i, m, n)``.
* ``S`` — 4x4 list of ints, ``S[i-1][n-1]`` = Fortran ``s(i, n)``.

The source assigns ``f(13..15, 1)`` five times each (column typo): the
DB keeps the literal overwrite semantics (columns 2..5 are zero for
m = 13..15).  Numerically irrelevant (< 1e-12 relative in the
x >= 10 tail) but preserved for faithfulness.
"""

from atomx.data import db


def __getattr__(name):
    if name in ("P", "Q", "F", "A", "S"):
        return db.load_wk_coeffs()[name]
    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}")
