"""Gates for the vendored XMCD reference-moment table."""
from __future__ import annotations

from pathlib import Path

import pytest

from atomx.reference_data import xmcd_moments as xm

DATA = Path(__file__).resolve().parent.parent / "data" / "xmcd_reference_moments.json"


@pytest.fixture(scope="module")
def refs():
    return xm.load(DATA)


@pytest.fixture(scope="module")
def n_h_band():
    return xm.load_n_h_band_values(DATA)


def test_table_loads_and_is_consistent(refs, n_h_band):
    """Schema, provenance and physical consistency of the frozen table."""
    assert set(refs) == {"Fe_bcc", "Co_hcp", "Ni_fcc"}
    assert xm.check_consistency(refs, n_h_band) == []


def test_moments_match_literature_anchors(refs):
    """Anchor the registered values to the widely-quoted literature numbers
    (Chen 1995 PRL as quoted in secondary sources; Stöhr 1999 review)."""
    assert refs["Fe_bcc"].m_orb == pytest.approx(0.09, abs=0.005)
    assert refs["Fe_bcc"].m_spin == pytest.approx(2.10, abs=0.12)
    assert refs["Co_hcp"].m_orb == pytest.approx(0.14, abs=0.01)
    assert refs["Co_hcp"].m_spin == pytest.approx(1.58, abs=0.05)
    assert refs["Ni_fcc"].m_orb == pytest.approx(0.05, abs=0.01)
    assert refs["Ni_fcc"].m_spin == pytest.approx(0.61, abs=0.06)


def test_orbital_to_spin_ordering(refs):
    """m_orb/m_spin is smallest for Fe and largest for Co — the canonical
    trend used as a cross-check of any sum-rule pipeline (registered r_orb:
    Fe ~0.041, Co ~0.081, Ni ~0.076)."""
    r = {name: ref.r_orb for name, ref in refs.items()}
    assert r["Fe_bcc"] < r["Ni_fcc"] < r["Co_hcp"]


def test_n_h_band_values(refs, n_h_band):
    """Band n_h values reproduce the sum-rule convention (3.39/2.49/1.45)."""
    assert n_h_band["Fe"] == pytest.approx(3.39, abs=1e-9)
    assert n_h_band["Co"] == pytest.approx(2.49, abs=1e-9)
    assert n_h_band["Ni"] == pytest.approx(1.45, abs=1e-9)
    for _name, ref in refs.items():
        assert ref.n_h == pytest.approx(n_h_band[ref.element], abs=0.1)
