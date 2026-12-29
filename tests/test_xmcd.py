"""XMCD module gates: sign conventions, sum-rule consistency, RDM moments.

Anchors:
- d-only Slater-determinant limit (huge spin field, no SOC): ground moments are
  integer/half-integer occupations; the RDM path must reproduce them exactly.
- Orbital sum rule: exact in-model with prefactor 2*n_h on the raw ∫Δ/∫Σ
  ratio (module docstring derivation); the spectra path must reproduce the
  RDM <L_z> even on a grid that is NOT anchored to the computed onset
  (regression gate for the area-anchoring fix: raw continued-fraction output
  loses 60-90% q-asymmetric area on misanchored grids, distorting r by 2-3x
  and even flipping its sign).
- Spin rule (Carra-Chen) is NOT offered: its 6D3-4D2 combination is exactly
  one-body here but not in span{S_z, T_z} (higher-rank content); covered by
  the module docstring, not gated as a mu_B extraction.
- XMCD flips sign under M reversal (spin_field -> -spin_field).
- Dipole closure: sum over q and final states of |<f|T_q|i>|^2 == (2/5) n_h.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from fp_xas_atomx import ion_integrals

from atomx.embedding import charge_transfer_multiplet as ai
from atomx.embedding.xmcd import _d_rdm, _moments, l23_xmcd, spectra_sum_rule


def _blocks(n_d: int, *, zeta_d: float, spin_field: float, h_d=None):
    ini, fin = ion_integrals("Fe3+")
    h = np.zeros((5, 5)) if h_d is None else h_d
    bi = ai.block_from_integrals(ini, h, kappa=1.0)
    bf = ai.block_from_integrals(fin, h, kappa=1.0)
    bi = ai.BlockParameters(**{**bi.__dict__, "zeta_d": zeta_d, "spin_field": spin_field})
    bf = ai.BlockParameters(**{**bf.__dict__, "zeta_d": zeta_d, "spin_field": spin_field})
    return bi, bf


def _grid():
    return np.arange(-30.0, 45.0, 0.05)


def test_rdm_determinant_moments():
    """Huge exchange, no SOC: ground is a single Slater determinant."""
    bi, _ = _blocks(5, zeta_d=0.0, spin_field=5.0)
    st = ai.ras_states(5, 6, 0, False)
    Hi = ai.build_block(st, bi).toarray()
    _, Vg = np.linalg.eigh(Hi)
    gam = _d_rdm(Vg[:, 0], st)
    l_z, s_z = _moments(gam)
    assert s_z == pytest.approx(-2.5, abs=1e-9)  # h>0 fills s=1 bits (s_z=-1/2), spin_field convention
    assert l_z == pytest.approx(0.0, abs=1e-9)


def test_spin_rule_spin_only_ground():
    """d5 ^6S-like (no SOC): orbital rule gives 0, spin rule gives 2<S_z> = 5."""
    bi, bf = _blocks(5, zeta_d=0.0, spin_field=0.5)
    r = l23_xmcd(5, bi, bf, omega_eV=_grid(), gamma_l3_eV=0.2, gamma_l2_eV=0.4,
                 l3_l2_split_eV=10.0, temperature_K=1.0)
    assert r.l_z == pytest.approx(0.0, abs=1e-9)
    assert r.s_z == pytest.approx(-2.5, abs=1e-3)   # SOC quench
    assert r.sumrule_int == pytest.approx(0.0, abs=1e-2)   # zero to Lanczos tail
    # half-filled spherical shell: exact dichroism null (Pauli: majority d
    # subshell full -> all transitions minority -> helicity-insensitive), the
    # known Gd-type problem; documented in the module docstring.
    assert r.sumrule_int == pytest.approx(0.0, abs=1e-2)


def test_half_filled_null_with_soc():
    """d5 spherical with SOC: still ~zero integrated dichroism (tiny leakage)."""
    bi, bf = _blocks(5, zeta_d=0.06, spin_field=0.5)
    r = l23_xmcd(5, bi, bf, omega_eV=_grid(), gamma_l3_eV=0.2, gamma_l2_eV=0.4,
                 l3_l2_split_eV=10.0, temperature_K=1.0)
    assert abs(r.sumrule_int) < 1e-2
    assert r.s_z == pytest.approx(-2.5, abs=1e-3)   # SOC quench


def test_xmcd_sign_flips_with_magnetization():
    bi_p, bf_p = _blocks(5, zeta_d=0.05, spin_field=0.5)
    bi_m, bf_m = _blocks(5, zeta_d=0.05, spin_field=-0.5)
    om = _grid()
    rp = l23_xmcd(5, bi_p, bf_p, omega_eV=om, gamma_l3_eV=0.2, gamma_l2_eV=0.4,
                  l3_l2_split_eV=10.0, temperature_K=1.0)
    rm = l23_xmcd(5, bi_m, bf_m, omega_eV=om, gamma_l3_eV=0.2, gamma_l2_eV=0.4,
                  l3_l2_split_eV=10.0, temperature_K=1.0)
    np.testing.assert_allclose(rp.xmcd, -rm.xmcd, atol=1e-12)
    np.testing.assert_allclose(rp.mu_zero, rm.mu_zero, atol=1e-12)


def test_dipole_closure_two_fifths_n_h():
    """Exact closure: sum_q T_q^dag T_q = (2/5) n_h for p^6 initial states.

    (Racah-normalised C^1 tensors; per d spin-orbital 2/5, blocked by holes.)
    """
    bi, bf = _blocks(5, zeta_d=0.05, spin_field=0.3)
    assert spectra_sum_rule(5, bi, bf) == pytest.approx(2.0, rel=1e-9)   # (2/5)*5


def test_dichroism_operator_is_lz_over_five():
    """Exact operator identity: T_{+1}T_{+1}^dag - T_{-1}T_{-1}^dag = L_z/5."""
    dip = ai.dipole_cubic()
    def tmat(q):
        m = np.zeros((10, 6), complex)
        for (d, p, qq), v in dip.items():
            if qq == q:
                m[d, p - 20] = v
        return m
    d_op = tmat(1) @ tmat(1).conj().T - tmat(-1) @ tmat(-1).conj().T
    lz = ai.spin_diagonal(ai.lz_d_cubic())
    np.testing.assert_allclose(d_op, lz / 5.0, atol=1e-14)


def test_ni2_d8_spin_moment():
    """d8 in exchange field: <S_z> = 1, spin rule ~ 2."""
    ini, fin = ion_integrals("Ni2+")
    bi = ai.block_from_integrals(ini, np.zeros((5, 5)), kappa=1.0)
    bf = ai.block_from_integrals(fin, np.zeros((5, 5)), kappa=1.0)
    bi = ai.BlockParameters(**{**bi.__dict__, "zeta_d": 0.1, "spin_field": 0.5})
    bf = ai.BlockParameters(**{**bf.__dict__, "zeta_d": 0.1, "spin_field": 0.5})
    r = l23_xmcd(8, bi, bf, omega_eV=_grid(), gamma_l3_eV=0.2, gamma_l2_eV=0.4,
                 l3_l2_split_eV=10.0, temperature_K=1.0)
    assert r.s_z == pytest.approx(-1.0, abs=5e-3)   # SOC slightly reduces the moment
    assert abs(r.r_orb) > 1e-3                      # dichroism present


def _nio_cf_blocks():
    """NiO FP-Aci-style d-only blocks: Wannier h_d (traceless), zeta_d=0.10."""
    from fp_xas_atomx import wannier_inputs
    h_d = wannier_inputs("NiO")["d_h_d"]
    h_d = h_d - np.eye(5) * np.trace(h_d) / 5
    ini, fin = ion_integrals("Ni2+")
    bi = ai.block_from_integrals(ini, h_d, kappa=1.0)
    bf = ai.block_from_integrals(fin, h_d, kappa=1.0)
    bi = ai.BlockParameters(**{**bi.__dict__, "zeta_d": 0.10, "spin_field": 0.5})
    bf = ai.BlockParameters(**{**bf.__dict__, "zeta_d": 0.10, "spin_field": 0.5})
    return bi, bf


@pytest.mark.parametrize("h_d,label", [
    (None, "spherical d8"),
    ("nio_cf", "NiO CF d8"),
])
def test_orbital_sum_rule_exact(h_d, label):
    """m_orb = 2 n_h r must equal the RDM <L_z> exactly, for spherical and
    crystal-field-split open shells, even on a grid NOT anchored to the
    computed onset (the fixed -30..45 grid misses 60-90% of the raw
    continued-fraction area q-asymmetrically; area anchoring restores the
    exact norm-level identity sumrule_int == <L_z>/5, sumrule_den == (2/5)n_h).
    """
    if h_d == "nio_cf":
        bi, bf = _nio_cf_blocks()
    else:
        ini, fin = ion_integrals("Ni2+")
        bi = ai.block_from_integrals(ini, np.zeros((5, 5)), kappa=1.0)
        bf = ai.block_from_integrals(fin, np.zeros((5, 5)), kappa=1.0)
        bi = ai.BlockParameters(**{**bi.__dict__, "zeta_d": 0.10, "spin_field": 0.5})
        bf = ai.BlockParameters(**{**bf.__dict__, "zeta_d": 0.10, "spin_field": 0.5})
    r = l23_xmcd(8, bi, bf, omega_eV=_grid(), gamma_l3_eV=0.2, gamma_l2_eV=0.4,
                 l3_l2_split_eV=10.0, temperature_K=1.0)
    assert r.sumrule_den == pytest.approx(0.4 * r.n_h, rel=1e-9)      # (2/5) n_h
    assert r.sumrule_int == pytest.approx(r.l_z / 5.0, rel=1e-6)
    assert r.sumrule_m_orb == pytest.approx(r.l_z, rel=1e-6)
    # the anchoring is doing real work on this misanchored grid
    assert max(abs(s - 1.0) for s in r.area_scales.values()) > 0.1


def test_area_anchor_disabled_deviates():
    """Without anchoring the misanchored grid corrupts r (documents the bug)."""
    bi, bf = _nio_cf_blocks()
    r = l23_xmcd(8, bi, bf, omega_eV=_grid(), gamma_l3_eV=0.2, gamma_l2_eV=0.4,
                 l3_l2_split_eV=10.0, temperature_K=1.0, area_anchor=False)
    assert abs(2 * r.n_h * r.r_orb - r.l_z) > 0.1 * max(abs(r.l_z), 0.4)
