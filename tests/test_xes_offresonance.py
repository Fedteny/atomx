"""Off-resonance KH (XES) gates for xes_sticks_blocked.

Anchors:
- Detuned KH must reproduce the joint-sector eigh + rixs() formula exactly
  (same physics, block factorisation; mirrors test_core_spectra_fast).
- The closure (sudden) limit must match far-detuned KH: at omega_in far
  above the intermediate multiplet the per-state denominators become a
  common 1/omega_in and A_f -> <f|T+ T|g>/omega_in.
- Total emitted intensity is conserved between the two polarisation
  channels at q_in = q_out for a closed p^6 shell?  No -- only the sum
  over BOTH q_out channels has a closure bound; here we only check the
  closure-mode identity sum_f |A_f|^2 * omega_in^2 == <g|T+T T+T|g>?  Too
  indirect; the two gates above are the physics.
"""
from __future__ import annotations

import numpy as np
import pytest

from atomx.embedding import core_spectra as cs
from atomx.embedding.ed_dmft import coulomb_cubic, interaction_table


def _sector(nd, h_d):
    tb = interaction_table(coulomb_cubic({"F0": 0, "F2": 9.0, "F4": 5.6}))
    W = cs.pd_coulomb({"F0pd": 0, "F2pd": 5.8, "G1pd": 4.3, "G3pd": 2.4})
    return cs.build_core_sector_mb(nd + 6, np.zeros(5), np.zeros((0, 2)), np.zeros((0, 2)), [],
                                   tb, W, zeta_p=8.0, zeta_d=0.08, h_d=h_d)


def _joint_rixs(st, H, omega_in, q_in=0, q_out=0, gamma=0.3):
    E, V = np.linalg.eigh(H)
    td = cs.dipole_tensor_mb(cs.ND)
    w, A = cs.rixs(E, V, st, td, omega_in, q_in=q_in, q_out=q_out, gamma=gamma,
                   ns=cs.ND)
    sel = np.abs(A) > 1e-14
    return w[sel], np.abs(A[sel]) ** 2


@pytest.mark.parametrize("nd", [8, 6])
def test_xes_blocked_matches_joint_rixs(nd):
    """Detuned-KH block path == joint-sector rixs() exactly (any detuning)."""
    rng = np.random.default_rng(nd + 100)
    A = rng.normal(size=(5, 5)) * 0.3
    h = (A + A.T) / 2
    st, H = _sector(nd, h)
    td = cs.dipole_tensor_mb(cs.ND)
    # intermediate energies bracket: detune above the whole p^5 manifold
    nso = cs.ND
    nc = np.array([bin(s >> nso).count("1") for s in st])
    i5 = np.where(nc == 5)[0]
    E5 = np.linalg.eigvalsh(H[np.ix_(i5, i5)])
    omega_in = E5.max() + 40.0
    w0, a0 = _joint_rixs(st, H, omega_in)
    w1, a1, _ = cs.xes_sticks_blocked(H, st, td, omega_in, ns=nso,
                                     q_in=0, q_out=0, gamma=0.3,
                                     temperature=0.0)
    assert a0.sum() == pytest.approx(a1.sum(), rel=1e-9)
    lo = min(w0.min(), w1.min()) - 1
    hi = max(w0.max(), w1.max()) + 1
    bins = np.linspace(lo, hi, 2000)
    h0 = np.histogram(w0, bins, weights=a0)[0]
    h1 = np.histogram(w1, bins, weights=a1)[0]
    assert np.abs(h0 - h1).max() < 1e-8 * max(h0.max(), 1e-30)


@pytest.mark.parametrize("nd", [8])
def test_xes_closure_matches_far_detuned(nd):
    """Sudden limit: closure == detuned KH at omega_in >> intermediate spread."""
    rng = np.random.default_rng(nd + 200)
    A = rng.normal(size=(5, 5)) * 0.3
    h = (A + A.T) / 2
    st, H = _sector(nd, h)
    td = cs.dipole_tensor_mb(cs.ND)
    nso = cs.ND
    nc = np.array([bin(s >> nso).count("1") for s in st])
    i5 = np.where(nc == 5)[0]
    E5 = np.linalg.eigvalsh(H[np.ix_(i5, i5)])
    # Detune far above the intermediate multiplet.  Per-stick corrections on
    # BRIGHT sticks scale as O(spread/omega) (measured ~4x spread/omega here);
    # dark-by-interference sticks cancel in the leading term and keep O(1)
    # relative corrections at any detuning, so they are excluded from the
    # per-stick gate (the total-sum gate still covers them).
    omega_hi = E5.max() + 1.0e4
    spread = E5.max() - E5.min()
    w_c, a_c, _ = cs.xes_sticks_blocked(H, st, td, omega_hi, ns=nso,
                                        q_in=0, q_out=0, closure=True,
                                        temperature=0.0)
    w_d, a_d, _ = cs.xes_sticks_blocked(H, st, td, omega_hi, ns=nso,
                                        q_in=0, q_out=0, gamma=0.3,
                                        temperature=0.0)
    np.testing.assert_allclose(w_c, w_d, atol=1e-12)
    assert a_c.sum() == pytest.approx(a_d.sum(), rel=1e-4)
    sel = a_c > 1e-3 * a_c.max()
    np.testing.assert_allclose(a_c[sel], a_d[sel], rtol=10.0 * spread / 1.0e4)
    # closure is gamma-free: same answer for any gamma (bright sticks; the
    # 1e-10 absolute intensity scale puts the dark floor at float epsilon)
    _, a_d2, _ = cs.xes_sticks_blocked(H, st, td, omega_hi, ns=nso,
                                       q_in=0, q_out=0, gamma=7.0,
                                       temperature=0.0)
    np.testing.assert_allclose(a_d2[sel], a_d[sel], rtol=1e-5)
