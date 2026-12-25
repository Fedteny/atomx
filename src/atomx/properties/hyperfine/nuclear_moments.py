"""Tabulated nuclear spins and magnetic moments.

Values taken from:
    N. J. Stone, "Table of nuclear magnetic dipole and electric quadrupole
    moments", IAEA INDC(NDS)-0658 (2014) and IAEA INDC(NDS)-0794 (2019).
    NIST Compilation of Atomic Spectra Database.

The authoritative copy of the table lives in ``atomx.data.atomx.db``
(``isotope_props`` group ``nuclear_moment`` / ``default_isotope_A``),
written by ``scripts_tmp/build_data_db.py``; this module is the typed
dataclass facade.  See ``docs/DATA_LAYER.md``.

Conventions
-----------
* Nuclear spin ``I`` is a rational number (integer or half-integer).
* Magnetic moment ``mu_I`` is in units of the nuclear magneton μ_N,
  following the convention μ_I = ⟨I, m=I | μ_z | I, m=I⟩ (the maximally
  stretched state), so the nuclear g-factor is ``g_I = mu_I / I``.
* Electric quadrupole moment ``Q`` is in barns (10⁻²⁴ cm²) and refers to
  the spectroscopic (intrinsic-in-the-body-frame) quadrupole moment.

Only a representative set of frequently-measured isotopes is shipped
initially; users can extend via :data:`NUCLEAR_MOMENTS` directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class NuclearMoment:
    """Static nuclear properties for a specific isotope.

    Attributes
    ----------
    Z : int
        Nuclear charge (number of protons).
    A : int
        Mass number.
    I : float
        Nuclear spin (integer or half-integer).
    mu_I : float
        Magnetic dipole moment in units of the nuclear magneton μ_N.
    Q : float
        Electric quadrupole moment in barns (10⁻²⁴ cm²).  Zero for I ≤ 1/2.
    name : str
        Human-readable label, e.g. ``"Cs-133"``.
    mass_u : float
        Atomic mass in unified atomic-mass units (1 u = 1/12 ¹²C mass).
        When zero (default) :meth:`mass_me` falls back to
        ``A × m_p/m_e``, adequate for isotope-shift estimates to ~0.1 %.
    r_rms_fm : float
        Nuclear charge RMS radius in femtometres (Angeli–Marinova 2013
        tabulation for light isotopes; empirical ``0.836 A^(1/3) + 0.570``
        for heavier).  When zero, callers should use
        :func:`atomx.potentials.nuclear._get_rrms_fm` as a fallback.
    """

    Z: int
    A: int
    I: float
    mu_I: float
    Q: float
    name: str
    mass_u: float = 0.0
    r_rms_fm: float = 0.0

    @property
    def g_I(self) -> float:
        """Nuclear g-factor g_I = μ_I / I (nuclear-magneton units)."""
        if self.I == 0:
            return 0.0
        return self.mu_I / self.I

    @property
    def mass_me(self) -> float:
        """Nuclear (not atomic) mass in electron-mass units.

        If ``mass_u`` is set, uses the atomic mass minus Z electron masses
        (nuclear mass = atomic mass − Z × m_e in energy-equivalent terms,
        but in u × PROTON_ELECTRON_MASS_RATIO for our purposes, with the
        Z × 1 electron-mass subtraction small).  Otherwise the simple
        ``A × m_p/m_e`` proxy is used.
        """
        from atomx.constants import PROTON_ELECTRON_MASS_RATIO
        if self.mass_u > 0:
            # 1 u ≈ 1822.888 m_e.  Subtract Z electrons.
            U_IN_ME = 1822.888486209
            return self.mass_u * U_IN_ME - self.Z
        return self.A * PROTON_ELECTRON_MASS_RATIO


# ---------------------------------------------------------------------------
# DB-backed tables
# ---------------------------------------------------------------------------

def _load_nuclear_moments() -> Dict[Tuple[int, int], NuclearMoment]:
    """Materialise the isotope table from the DB (isotope_props)."""
    from atomx.data import db

    moments = db.load_isotope_props()["nuclear_moment"]
    table: Dict[Tuple[int, int], NuclearMoment] = {}
    for key, props in moments.items():
        Z, A = (int(p) for p in key.split(":"))
        table[(Z, A)] = NuclearMoment(
            Z=Z, A=A,
            I=float(props["I"]),
            mu_I=float(props["mu_I"]),
            Q=float(props["Q"]),
            name=str(props["name"]),
            mass_u=float(props["mass_u"]),
            r_rms_fm=float(props["r_rms_fm"]),
        )
    return table


def _load_default_a() -> Dict[int, int]:
    """Materialise the default-isotope map from the DB (isotope_props)."""
    from atomx.data import db

    rows = db.load_isotope_props()["default_isotope_A"]
    return {int(z): int(props["value"]) for z, props in rows.items()}


# ---------------------------------------------------------------------------
# Default-isotope convenience map (most abundant stable isotope per element)
# ---------------------------------------------------------------------------


def default_isotope(Z: int) -> int:
    """Return the default mass number A for element Z (most common with I≠0)."""
    table = _load_default_a()
    if Z not in table:
        raise KeyError(
            f"No default isotope tabulated for Z={Z}. "
            f"Known: {sorted(table.keys())}"
        )
    return table[Z]


def nuclear_moment(Z: int, A: int | None = None) -> NuclearMoment:
    """Look up tabulated nuclear properties for isotope (Z, A).

    If ``A`` is ``None``, :func:`default_isotope` picks the standard choice.
    """
    if A is None:
        A = default_isotope(Z)
    key = (Z, A)
    table = _load_nuclear_moments()
    if key not in table:
        raise KeyError(
            f"No tabulated moments for (Z={Z}, A={A}). "
            f"Available: {sorted(table.keys())}"
        )
    return table[key]


def g_factor(Z: int, A: int | None = None) -> float:
    """Nuclear g-factor g_I = μ_I/I for isotope (Z, A)."""
    return nuclear_moment(Z, A).g_I


def __getattr__(name: str):
    """PEP 562 module-level lazy materialisation.

    ``NUCLEAR_MOMENTS`` and ``_DEFAULT_A`` are served from the DB on first
    access so importers keep their historical module attributes.  Note
    PEP 562 fires only on module-attribute access, NOT on function-global
    name lookup — accessor functions above call the ``_load_*`` helpers
    explicitly (the same pitfall as ``qedmod.mohr_se.klamaq_f``).
    """
    if name == "NUCLEAR_MOMENTS":
        table = _load_nuclear_moments()
        globals()["NUCLEAR_MOMENTS"] = table
        return table
    if name == "_DEFAULT_A":
        table = _load_default_a()
        globals()["_DEFAULT_A"] = table
        return table
    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}")
