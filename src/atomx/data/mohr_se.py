"""Hydrogenic self-energy function ``F(Zα)`` — FAC/Indelicato–Mohr tabulation.

LAZY SHIM over :mod:`atomx.data.db` — the tabulated values live in
``atomx/data/atomx.db`` (generated from FAC 1.1.x ``faclib/coulomb.c``
static arrays by ``scripts_tmp/build_data_db.py``; see the ``meta``
table for the source sha256).  The module-level data names
(``Z_GRID``, ``TABLE``, ``SD_Z_GRID``, ``SD_TABLE``, ``BETHE_LOG``) are
materialised from the DB on first access, so importers keep working
unchanged.  ``SD_ROWS`` (structural row identity), ``CITATION`` and
:func:`klamaq_f` (logic, not data) stay here.

This table is the *authoritative* hydrogenic self-energy function for the
point-nucleus Coulomb problem (plus FAC's tabulated finite-Fermi-radius
correction).  It replaces an earlier table whose values agreed with the
published function only at ``Z = 1`` and diverged with the wrong
``Z``-dependence thereafter — by 2.5x at ``Z = 10`` and 14.7x at ``Z = 92``.
See ``docs/archive/2026-09/PHYSICS_NUMERICS_REVIEW_2026-09-19.md`` finding C2.

Citations
---------
- P. J. Mohr, Phys. Rev. A 26, 2338 (1982); Phys. Rev. A 46, 4421 (1992).
- P. Indelicato and P. J. Mohr, Theor. Chim. Acta 80, 207 (1991);
  Phys. Rev. A 46, 172 (1992).
- V. A. Yerokhin and V. M. Shabaev, J. Phys. Chem. Ref. Data 44, 033103
  (2015) — used to validate the ``Z``-dependence independently.
- Values transcribed from FAC 1.1.x ``faclib/coulomb.c`` static arrays
  ``_qed_za``, ``_qed_se0``, ``_qed_se1``, ``_zd``, ``_sd`` and ``_bethe``
  (programmatically, not by hand; K/L-shell rows are ``round(se0+se1, 5)``,
  the historical five-decimal transcription).

Units and normalisation
-----------------------
``F`` is dimensionless and the self-energy of a point-nucleus hydrogenic
one-electron orbital with principal quantum number ``n`` and Dirac quantum
number ``kappa`` is

    ``E_SE = (α / π n³) · (Zα)⁴ · F(Zα) · m_e c²``

with ``α`` the fine-structure constant.  In Hartree units ``m_e c² = 1/α²``,
so ``E_SE = (Zα)⁴ F / (π α n³)`` — the same prefactor FAC uses
(``c = (Zα)⁴/(π n³ α); r0 = r * c``).

Coverage
--------
* ``TABLE``: ``1s1/2``, ``2s1/2``, ``2p1/2``, ``2p3/2`` on the fine
  ``Z_GRID`` (1…120, from FAC ``_qed_se0 + _qed_se1``).
* ``SD_TABLE``: every ``n <= 5`` orbital with ``|kappa| <= 3`` on the
  coarser ``SD_Z_GRID`` (from FAC ``_sd``), which carries the full
  ``l``/``j`` dependence the old table discarded.
* ``BETHE_LOG`` + :func:`klamaq_f`: FAC's analytic Bethe-logarithm form,
  the fallback for ``n > 5`` (the old code used ``F(1s)/n³``, which has
  the wrong ``l`` dependence entirely).
"""

from __future__ import annotations

from atomx.data import db

CITATION = (
    "Mohr (PRA 26, 2338, 1982); Mohr (PRA 46, 4421, 1992); "
    "Indelicato & Mohr (Theor. Chim. Acta 80, 207, 1991); "
    "FAC 1.1.x faclib/coulomb.c; validated against Yerokhin & Shabaev, "
    "J. Phys. Chem. Ref. Data 44, 033103 (2015)."
)

#: (n, kappa) row order of ``SD_TABLE`` (FAC ``_sd`` row order).
SD_ROWS: tuple[tuple[int, int], ...] = (
    (1, -1), (2, -1), (2, 1), (2, -2), (3, -1),
    (3, 1), (3, -2), (3, 2), (3, -3), (4, -1),
    (4, 1), (4, -2), (4, 2), (4, -3), (5, -1),
    (5, 1), (5, -2), (5, 2), (5, -3),
)


def __getattr__(name):
    if name in ("Z_GRID", "TABLE", "SD_Z_GRID", "SD_TABLE", "BETHE_LOG"):
        return db.load_mohr_se()[name]
    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}")


def klamaq_f(n: int, kappa: int) -> float:
    """FAC ``Klamaq``: analytic Bethe-logarithm estimate of ``F(Zα)``.

    ``F = (4/3)[ -ln k0(n,l) ± (3/8)/(l(l+1)) ]`` — the small-``Z`` limit
    of the one-loop self-energy remainder.  Used for ``n > 5``, where no
    numerical table is available; unlike the old ``F(1s)/n³`` fallback it
    carries the correct ``l`` and ``kappa`` dependence.
    """
    l = kappa if kappa > 0 else -kappa - 1
    if l < 0 or l >= n:
        raise ValueError(f"Klamaq: no Bethe logarithm for n={n}, kappa={kappa}")
    if n <= 8:
        loc = (n * n - n) // 2 + l + 1
        # NB: explicit loader call, not a bare global — PEP 562 __getattr__
        # only fires on module-attribute access, not function-global lookup.
        term = -db.load_mohr_se()["BETHE_LOG"][loc - 1]
    else:
        # FAC's short _bethe array ends at n=8.  NIST Technical Note 1467
        # supplies the hydrogenic values through n=200, avoiding both a
        # missing-data failure and a fabricated low-n substitution.
        from atomx.data.nist_bethe_log import BETHE_LOG_NIST
        row = BETHE_LOG_NIST.get(n)
        if row is None or l >= len(row):
            raise ValueError(f"Klamaq: no Bethe logarithm for n={n}, kappa={kappa}")
        term = -row[l]
    if kappa > 0:
        term -= (3.0 / 8.0) / (l * (2 * l + 1))
    else:
        term += (3.0 / 8.0) / ((l + 1) * (2 * l + 1))
    return (4.0 / 3.0) * term
