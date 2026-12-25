"""Per-isotope nuclear-structure constants (Zemach radii, polarisabilities).

LAZY SHIM over :mod:`atomx.data.db` — ``TABLE`` is materialised from the
``isotope_props`` dataset (group ``nuclear_structure``) on first access;
importers keep working unchanged.  Values are literature transcriptions
(CODATA 2022 and the citations below) with no machine-readable source —
the generator (``scripts_tmp/build_data_db.py``) carries the
transcription and the DB is authoritative.

Citation
--------
- CODATA 2022 recommended values (proton Zemach radius reconciling
  Mainz 2011 elastic-scattering and muonic-H spectroscopy).
- J. Friar & I. Sick, *Phys. Rev. C* **88**, 034003 (2013) — ³He
  Zemach moment.
- Friar, Payne, Preedom (2005) — deuteron Zemach radius.
- C. E. Carlson, V. Nazaryan, K. Griffioen, *Phys. Rev. Lett.* **107**,
  020401 (2011) — proton polarisability contribution to H 1s
  hyperfine splitting.
- Khriplovich et al. — deuteron polarisability.

Units
-----
Zemach radii are in femtometres (fm).  Polarisability corrections are
dimensionless fractional shifts (δ_pol) of the hyperfine splitting.
"""

from __future__ import annotations

from dataclasses import dataclass

from atomx.data import db

CITATION = (
    "CODATA 2022; Friar & Sick, PRC 88, 034003 (2013); "
    "Carlson, Nazaryan, Griffioen, PRL 107, 020401 (2011)."
)


@dataclass(frozen=True)
class NuclearStructureConstants:
    """Nuclear-structure inputs for the hyperfine correction ladder.

    Attributes
    ----------
    zemach_radius_fm
        Zemach moment  r_Z  in femtometres.
    polarisability_fraction
        Fractional correction δ_pol to the hyperfine splitting due to
        nuclear polarisability.
    """

    zemach_radius_fm: float
    polarisability_fraction: float


def __getattr__(name):
    if name == "TABLE":
        groups = db.load_isotope_props()
        return {
            iso: NuclearStructureConstants(
                props["zemach_radius_fm"],
                props["polarisability_fraction"])
            for iso, props in groups["nuclear_structure"].items()
        }
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
