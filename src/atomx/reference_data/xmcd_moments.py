"""Published Fe/Co/Ni XMCD sum-rule moments: reader and consistency checks.

The vendored JSON (``data/xmcd_reference_moments.json``) registers the frozen
reference magnetic moments for the XMCD sum-rule evidence gate: element-
specific m_spin and m_orb derived from L2,3 XMCD sum rules on in-situ grown
films (Chen et al., PRL 75, 152 (1995) for Fe/Co; Chen et al., PRB 42, 7262
(1990) for Ni), as tabulated in the Stöhr review (JMMM 200, 470 (1999)).

The spread between the primary-citation values as quoted in secondary
literature and the review tabulation is registered per system instead of
being silently averaged; both endpoints carry their provenance.

Comparison contract for the evidence gate:
- atomx sum-rule outputs (``embedding.xmcd.XMCDResult.sumrule_m_orb`` /
  effective spin moment) are compared against ``m_orb`` / ``m_spin``;
- the atomx-side 3d hole count n_h comes from the atomx ground-state d
  occupation and MUST be declared next to the comparison (the reference
  analyses used the band-structure n_h values registered under
  ``n_h_band_values``);
- agreement is judged against the registered spread, and the ~7% intrinsic
  accuracy of the experimental sum rules (Chen 1995) is part of the budget.

Dataset location is the caller's responsibility, as for the other readers in
this package; nothing here touches the network.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

#: conventional 3d electron count of the neutral atom (Ar core + 3d^n 4s^m)
D_CONFIG = {"Fe": 6, "Co": 7, "Ni": 8}


@dataclass(frozen=True)
class ReferenceMoments:
    """Frozen experimental moments of one reference system."""

    system: str
    element: str
    structure: str
    m_spin: float
    m_orb: float
    n_h: float
    m_spin_spread: tuple[float, float]
    m_orb_spread: tuple[float, float]
    sources: tuple[str, ...]

    @property
    def r_orb(self) -> float:
        """Orbital-to-total ratio m_orb / (m_spin + m_orb)."""
        return self.m_orb / (self.m_spin + self.m_orb)


def load(path: str | Path) -> dict[str, ReferenceMoments]:
    """Read the reference JSON into system-keyed dataclasses."""
    raw = json.loads(Path(path).read_text())
    out = {}
    for name, s in raw["systems"].items():
        out[name] = ReferenceMoments(
            system=name,
            element=s["element"],
            structure=s["structure"],
            m_spin=float(s["m_spin"]),
            m_orb=float(s["m_orb"]),
            n_h=float(s["n_h"]),
            m_spin_spread=tuple(s["value_spread"]["m_spin"]),
            m_orb_spread=tuple(s["value_spread"]["m_orb"]),
            sources=tuple(s["sources"]),
        )
    return out


def load_n_h_band_values(path: str | Path) -> dict[str, float]:
    """Band-structure 3d hole counts used by the reference analyses."""
    raw = json.loads(Path(path).read_text())
    return {k: float(v) for k, v in raw["n_h_band_values"].items()
            if k != "note"}


def check_consistency(refs: dict[str, ReferenceMoments],
                      n_h_band: dict[str, float]) -> list[str]:
    """Physical sanity checks on the registered table; returns problems."""
    problems = []
    for name, r in refs.items():
        if r.element not in D_CONFIG:
            problems.append(f"{name}: unexpected element {r.element}")
            continue
        # holes + d electrons must sit inside the 3d band (10 spin-orbitals)
        if not 0 < r.n_h <= 10 - D_CONFIG[r.element] + 2:
            problems.append(f"{name}: n_h {r.n_h} inconsistent with 3d band")
        if not (0 < r.m_orb < r.m_spin):
            problems.append(f"{name}: moments not ordered 0 < m_orb < m_spin")
        if not (r.m_spin_spread[0] <= r.m_spin <= r.m_spin_spread[1]):
            problems.append(f"{name}: m_spin outside registered spread")
        if not (r.m_orb_spread[0] <= r.m_orb <= r.m_orb_spread[1]):
            problems.append(f"{name}: m_orb outside registered spread")
        nb = n_h_band.get(r.element)
        if nb is None or abs(nb - r.n_h) > 0.1:
            problems.append(
                f"{name}: tabulated n_h {r.n_h} disagrees with band value {nb}")
        # spread must be ordered and contain a physically positive interval
        for label, sp in (("m_spin", r.m_spin_spread), ("m_orb", r.m_orb_spread)):
            if not (0 < sp[0] <= sp[1]):
                problems.append(f"{name}: {label} spread not ordered/positive")
    return problems
