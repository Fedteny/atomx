"""K-edge Kalpha XES module gates.

Anchors:
- Closed shell d^0: total emission strength = 1 (single 1s hole -> only the
  3 same-spin 2p SOs emit, spin-diagonal dipole filling the hole; each
  |gaunt(0,0,1,1,m)|^2 = 1/3 Racah C^1 weight, so 3 x 1/3 = 1), independent
  of the monopole shifts. Configuration-exact in n_d.
- Atomic limit (d^0, no 2p-3d multiplet): Kalpha1/Kalpha2 branching = 2:1
  from the 2p spin-orbit doublet degeneracies (4 j=3/2 vs 2 j=1/2).
- Closure: sum of sticks == <i|D+ D|i> for the lowest ion state, computed
  independently in the determinant basis.
- Multiplet: with d electrons the sticks cluster around the 2:1 positions
  and the total strength is conserved (sum rule is configuration-exact).
"""
from __future__ import annotations

import numpy as np
import pytest

from atomx.embedding import kedge_xes as kx
from atomx.embedding.charge_transfer_multiplet import BlockParameters

PD = {"F0pd": 7.5, "F2pd": 8.23, "G1pd": 6.43, "G3pd": 3.65}


def _block(zeta_p, zeta_d=0.083, F0=0.0, F2=9.8, F4=6.1):
    return BlockParameters(h_d=np.zeros((5, 5)), F0dd=F0, F2dd=F2, F4dd=F4,
                           zeta_d=zeta_d, zeta_p=zeta_p)


def test_closed_shell_total_strength():
    """d^0 1s^1 2p^6: sum of sticks = 1.

    One 1s hole -> only the 3 same-spin 2p SOs emit (dipole is spin-diagonal),
    each with Racah weight |gaunt(0,0,1,1,m)|^2 = 1/3, so 3 x 1/3 = 1.
    """
    w, a = kx.kalpha_sticks(_block(zeta_p=0.0), PD, 0, U_sp=20.0, U_sd=3.0,
                            eps_1s=-100.0)
    assert a.sum() == pytest.approx(1.0, rel=1e-10)
    sel = a > 1e-12
    assert sel.sum() == 3                      # 3 same-spin 2p emitters
    assert np.allclose(w[sel], w[sel][0])      # zeta_p = 0: one degenerate line
    assert np.allclose(a[sel], 1.0 / 3.0)      # Racah weight per channel
    # photon energy = (eps_1s + 6 U_sp) - (2 eps_1s + 10 U_sp) = -eps_1s - 4 U_sp
    assert w[sel][0] == pytest.approx(100.0 - 80.0, rel=1e-9)


def test_kalpha_doublet_branching_2_1():
    """Atomic limit: Kalpha1 (2p3/2) : Kalpha2 (2p1/2) = 2:1 integrated.

    A single 1s spin hole is filled only by the 3 same-spin 2p electrons,
    which project onto 3 j=3/2 + 2 j=1/2 final hole states, so the spectrum
    shows 3+2 sticks; the integrated branches keep the statistical 2:1 ratio.
    SOC energies: j=3/2 hole at +zeta_p/2, j=1/2 hole at -zeta_p.
    """
    w, a = kx.kalpha_sticks(_block(zeta_p=11.83), PD, 0, U_sp=0.0, U_sd=0.0)
    sel = a > 1e-10
    w, a = w[sel], a[sel]
    i1 = a[w > 0].sum()          # Kalpha1 branch (2p3/2 holes, +zeta_p/2)
    i2 = a[w < 0].sum()          # Kalpha2 branch (2p1/2 holes, -zeta_p)
    assert i2 / i1 == pytest.approx(0.5, rel=1e-6)
    assert i1 + i2 == pytest.approx(1.0, rel=1e-10)


def test_closure_sumrule_against_determinant_basis():
    """Sum of sticks == <i|D+ D|i> computed by applying D to the ion ground
    state directly in the determinant basis (independent of the final-sector
    diagonalisation path used inside kalpha_sticks)."""
    from atomx.embedding.ed_dmft import _apply_c, _apply_cdag
    blk = _block(zeta_p=11.83, zeta_d=0.08)
    n_d = 2
    st_i, H_i = kx.build_kx_sector(n_d, 1, 6, block=blk, PD=PD, U_sp=15.0, U_sd=4.0)
    _, V_i = np.linalg.eigh(H_i)
    st_f, _ = kx.build_kx_sector(n_d, 2, 5, block=blk, PD=PD, U_sp=15.0, U_sd=4.0)
    t = kx.emission_dipole()
    fidx = {ss: k for k, ss in enumerate(st_f)}
    # psi_f = D @ V_i[:, 0] built deterministically
    psi = np.zeros(len(st_f), complex)
    for (sb, pb, _q), v in t.items():
        for n, s in enumerate(st_i):
            c = V_i[n, 0]
            if c == 0 or not (s >> pb) & 1 or (s >> sb) & 1:
                continue
            s1, g1 = _apply_c(s, pb)
            s2, g2 = _apply_cdag(s1, sb)
            m = fidx.get(s2)
            if m is not None:
                psi[m] += v * g2 * g1 * c
    _, a = kx.kalpha_sticks(blk, PD, n_d, U_sp=15.0, U_sd=4.0)
    assert a.sum() == pytest.approx(float(np.vdot(psi, psi).real), rel=1e-10)


def test_total_strength_conserved_with_d_electrons():
    """d^n: total Kalpha strength stays 1 (configuration-exact closure).

    D+ D is a purely core operator (1s/2p only), so <i|D+ D|i> = 3 x 1/3 = 1
    for any d-count; multiplet only redistributes strength into Kalpha'
    satellites.
    """
    for n_d in (1, 5, 8):
        blk = _block(zeta_p=11.83, zeta_d=0.08)
        w, a = kx.kalpha_sticks(blk, PD, n_d, U_sp=15.0, U_sd=4.0)
        assert a.sum() == pytest.approx(1.0, rel=1e-8)


def test_satellite_structure_appears_with_multiplet():
    """d^2 with full multiplet: more than two sticks (Kalpha' satellites)."""
    blk = _block(zeta_p=11.83, zeta_d=0.08)
    w, a = kx.kalpha_sticks(blk, PD, 2, U_sp=15.0, U_sd=4.0)
    sel = a > 1e-6 * a.max()
    assert sel.sum() > 2


def test_kalpha_multiplet_is_caused_by_pd_exchange():
    """Causality gate: zeroing the 2p-3d Slater multipole (keeping F0pd and
    the d-d table) must change the d^2 emission spectrum.  Guards against a
    silently inert two-body path (an inverted occupancy pre-check once made
    every pd term a no-op while this suite still passed)."""
    PD0 = {"F0pd": PD["F0pd"], "F2pd": 0.0, "G1pd": 0.0, "G3pd": 0.0}
    blk = _block(zeta_p=11.83, zeta_d=0.08)
    w1, _ = kx.kalpha_sticks(blk, PD, 2, U_sp=15.0, U_sd=4.0)
    w0, _ = kx.kalpha_sticks(blk, PD0, 2, U_sp=15.0, U_sd=4.0)
    assert not np.allclose(np.sort(w1), np.sort(w0))


# --------------------------------------------------------------------- Kbeta
PD3 = {"F0pd": 7.5, "F2pd": 8.23, "G1pd": 6.43, "G3pd": 3.65}
PD3_MONO = {"F0pd": 7.5, "F2pd": 0.0, "G1pd": 0.0, "G3pd": 0.0}


def test_kbeta_closed_shell_total_strength():
    """d^0 1s^1 2p^6 3p^6: sum = 1 (3 same-spin 3p emitters x 1/3), photon
    energy = -eps_1s - 4 U_s3p (same closure form as Kalpha)."""
    w, a = kx.kbeta_sticks(_block(zeta_p=0.0), PD3, 0, U_s3p=15.0, eps_1s=-100.0)
    assert a.sum() == pytest.approx(1.0, rel=1e-10)
    sel = a > 1e-12
    assert sel.sum() == 3
    assert np.allclose(w[sel], w[sel][0])
    assert np.allclose(a[sel], 1.0 / 3.0)
    assert w[sel][0] == pytest.approx(100.0 - 60.0, rel=1e-9)


def test_kbeta_doublet_branching_2_1():
    """Atomic limit: integrated Kbeta1 : Kbeta2 = 2:1 (3p SOC doublet)."""
    w, a = kx.kbeta_sticks(_block(zeta_p=0.0), PD3, 0, U_s3p=0.0, zeta_3p=3.5)
    sel = a > 1e-10
    i1 = a[sel & (w > 0)].sum()
    i2 = a[sel & (w < 0)].sum()
    assert i2 / i1 == pytest.approx(0.5, rel=1e-6)
    assert i1 + i2 == pytest.approx(1.0, rel=1e-10)


def test_kbeta_closure_sumrule_against_determinant_basis():
    """Sum of sticks == <i|D+ D|i> in the determinant basis (independent of
    the final-sector diagonalisation path inside kbeta_sticks)."""
    from atomx.embedding.ed_dmft import _apply_c, _apply_cdag
    blk = _block(zeta_p=0.0, zeta_d=0.08)
    n_d = 2
    st_i, H_i = kx.build_kb_sector(n_d, 1, 6, block=blk, PD3=PD3, zeta_3p=3.5,
                                   U_s3p=15.0)
    _, V_i = np.linalg.eigh(H_i)
    st_f, _ = kx.build_kb_sector(n_d, 2, 5, block=blk, PD3=PD3, zeta_3p=3.5,
                                 U_s3p=15.0)
    t = kx.emission_dipole(kx.NP3)
    fidx = {ss: k for k, ss in enumerate(st_f)}
    psi = np.zeros(len(st_f), complex)
    for (sb, pb, _q), v in t.items():
        for n, s in enumerate(st_i):
            c = V_i[n, 0]
            if c == 0 or not (s >> pb) & 1 or (s >> sb) & 1:
                continue
            s1, g1 = _apply_c(s, pb)
            s2, g2 = _apply_cdag(s1, sb)
            m = fidx.get(s2)
            if m is not None:
                psi[m] += v * g2 * g1 * c
    _, a = kx.kbeta_sticks(blk, PD3, n_d, U_s3p=15.0, zeta_3p=3.5)
    assert a.sum() == pytest.approx(float(np.vdot(psi, psi).real), rel=1e-10)


def test_kbeta_strength_conserved_with_d_electrons():
    """d^n: total Kbeta strength stays 1 (D+ D is purely core)."""
    for n_d in (1, 5, 8):
        blk = _block(zeta_p=0.0, zeta_d=0.08)
        w, a = kx.kbeta_sticks(blk, PD3, n_d, U_s3p=15.0, zeta_3p=3.5)
        assert a.sum() == pytest.approx(1.0, rel=1e-8)


def test_kbeta_satellites_caused_by_3p3d_exchange():
    """Kbeta' satellite causality: with the full 3p-3d Slater the d^2 spectrum
    carries ~17% of strength more than 8 eV below the main line; with the
    multipole zeroed (F0pd only) every stick sits inside the 3p doublet
    window (1.5*zeta_3p = 5.25 eV) and the satellite fraction is exactly 0."""
    blk = _block(zeta_p=0.0, zeta_d=0.08)
    w, a = kx.kbeta_sticks(blk, PD3, 2, U_s3p=15.0, zeta_3p=3.5)
    sat = a[w < w.max() - 8.0].sum()
    assert sat > 0.05
    w0, a0 = kx.kbeta_sticks(blk, PD3_MONO, 2, U_s3p=15.0, zeta_3p=3.5)
    bright = a0 > 1e-10 * a0.max()
    assert w0[bright].max() - w0[bright].min() < 5.5     # doublet window only
    assert a0[w0 < w0.max() - 8.0].sum() == pytest.approx(0.0, abs=1e-12)
    assert a0.sum() == pytest.approx(1.0, rel=1e-8)


def test_kbeta_thermal_multiplet_averaging():
    """temperature_K > 0: Boltzmann population of the ion d^N multiplet.

    Total strength is conserved (configuration-exact closure holds per
    initial state and weights sum to 1), and the thermal spectrum differs
    from T = 0 because excited ion terms emit at shifted photon energies.
    """
    blk = _block(zeta_p=0.0, zeta_d=0.08)
    w0, a0 = kx.kbeta_sticks(blk, PD3, 2, U_s3p=15.0, zeta_3p=3.5)
    wT, aT = kx.kbeta_sticks(blk, PD3, 2, U_s3p=15.0, zeta_3p=3.5,
                             temperature_K=300.0)
    assert aT.sum() == pytest.approx(1.0, rel=1e-8)
    b0 = (a0 > 1e-10 * a0.max()).sum()
    bT = (aT > 1e-10 * aT.max()).sum()
    assert bT > b0
