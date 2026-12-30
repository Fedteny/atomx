"""Analytic gates for the Kramers-Heisenberg RIXS machinery (band_rixs).

Each gate constructs the smallest transition-space problem with a
hand-computable answer, exercising exactly one convention at a time:
t1 conjugation pattern, t2 core-hole contraction + window alignment,
and the oscillator-strength energy denominator (including the literal
BRIXS 27.211 constant).
"""

import numpy as np

from atomx.embedding.band_rixs import (
    HA_TO_EV_BRIXS,
    BseStates,
    kh_t1,
    kh_t2,
    osc_strength,
)


def _mk_states(koulims, smap, evals, eigvecs):
    return BseStates(
        koulims=np.asarray(koulims, dtype=np.int64),
        smap=np.asarray(smap, dtype=np.int64),
        evals=np.asarray(evals, dtype=np.float64),
        eigvecs=np.asarray(eigvecs, dtype=np.complex128),
    )


def _mk_pmat(pvals, nk):
    """pvals: (nk, 3, nb_a, nb_b) complex -> {k: array}."""
    return {k + 1: np.asarray(pvals[k], dtype=np.complex128)
            for k in range(nk)}


def test_t1_single_transition_convention():
    """1 k-point, 1 core transition (j=2, i=1), identity eigenvector.

    t1(0) must equal conj( <2k| e1.p |1k> ) = conj(P . pol_in)."""
    core = _mk_states(
        koulims=[[2, 2, 1, 1]],
        smap=[[2, 1, 1]],
        evals=[1.0],
        eigvecs=[[1.0 + 0.0j]],
    )
    rng = np.random.default_rng(7)
    p = rng.normal(size=(1, 3, 1, 2)) + 1j * rng.normal(size=(1, 3, 1, 2))
    pmat = _mk_pmat(p, 1)
    pol = np.array([0.3, -0.5, 0.8])
    # P[p] = pmat[1][p, i_lab-1=0, j_lab-1=1]
    expect = np.sum(np.conj(p[0, :, 0, 1]) * pol)
    got = kh_t1(core, pmat, pol)
    assert got.shape == (1,)
    assert abs(got[0] - expect) < 1e-12


def test_t1_eigenvector_contraction():
    """t1 = A^T t_vec (plain transpose): exciton as superposition of two
    transitions with known dipoles."""
    core = _mk_states(
        koulims=[[2, 3, 1, 1]],  # nu=2, no=1
        smap=[[2, 1, 1], [3, 1, 1]],  # t=0: (j=2,i=1,k=1); t=1: (j=3,...)
        evals=[1.0, 1.1],
        eigvecs=[[0.6 + 0.1j, 0.0 + 0.0j],
                 [0.0 + 0.0j, 0.8 - 0.2j]],
    )
    rng = np.random.default_rng(11)
    p = rng.normal(size=(1, 3, 1, 3)) + 1j * rng.normal(size=(1, 3, 1, 3))
    pmat = _mk_pmat(p, 1)
    pol = np.array([1.0, 0.0, 0.0])
    d2 = np.conj(p[0, 0, 0, 1])  # transition (j=2,i=1), pol x
    d3 = np.conj(p[0, 0, 0, 2])  # transition (j=3,i=1)
    t1 = kh_t1(core, pmat, pol)
    assert abs(t1[0] - (0.6 + 0.1j) * d2) < 1e-12
    assert abs(t1[1] - (0.8 - 0.2j) * d3) < 1e-12


def test_t2_core_hole_contraction_and_alignment():
    """1 k-point. Core: conduction {2..3}, core levels {1}. Optical:
    conduction {2..4} (one extra), valence {5..5}.

    prod((j,i_o,k), lam) = sum_{i_c} conj(A_c(j, i_c, lam)) <i_o|e2.p|i_c>
    t2(n, lam) = sum_{t'} A_o(t', n) prod(t', lam)
    The extra optical conduction band (j=4) must enter with zero product
    (window alignment pads core's shorter conduction window with zeros)."""
    # core: nu=2 (bands 2,3), no=1 (band 1)
    core = _mk_states(
        koulims=[[2, 3, 1, 1]],
        smap=[[2, 1, 1], [3, 1, 1]],
        evals=[1.0, 1.1],
        eigvecs=[[0.5 + 0.0j, 0.1j],
                 [0.2 - 0.1j, -0.4 + 0.0j]],
    )
    # optical: nu=3 (bands 2,3,4), no=1 (band 5)
    optical = _mk_states(
        koulims=[[2, 4, 5, 5]],
        smap=[[2, 5, 1], [3, 5, 1], [4, 5, 1]],
        evals=[0.2, 0.3, 0.4],
        eigvecs=[[1.0 + 0.0j, 0.0j, 0.0j],
                 [0.0 + 0.0j, 1.0 + 0.0j, 0.0j],
                 [0.0 + 0.0j, 0.0j, 1.0 + 0.0j]],
    )
    rng = np.random.default_rng(13)
    # pmat bands: from-index up to 1 (core), to-index up to 5 (optical uo)
    p = rng.normal(size=(1, 3, 1, 5)) + 1j * rng.normal(size=(1, 3, 1, 5))
    pmat = _mk_pmat(p, 1)
    pol = np.array([0.0, 1.0, 0.0])
    # <i_o=5 | e2.p | i_c=1> = sum_p pol[p] p[p, 0, 4]
    m = np.einsum("p,p->", p[0, :, 0, 4], pol)
    a_c = core.eigvecs.reshape(2, 1, 2)  # (j, i_c, lam)
    prod = np.einsum("jil,ik->jkl", a_c.conj(),
                     np.array([[m]]))[:, 0, :]  # (j_c, lam)
    # optical eigenvectors are identity -> t2(n=j_rel, lam) = prod_matrix[n]
    t2 = kh_t2(core, optical, pmat, pol)
    expect = np.zeros((3, 2), dtype=np.complex128)
    expect[:2, :] = prod
    assert np.max(np.abs(t2 - expect)) < 1e-12
    assert np.all(t2[2, :] == 0.0)  # padded band is exactly zero


def test_osc_strength_denominator():
    """Single intermediate state: osc = t2*t1*(-1)/(E*27.211 - w + i*gam)."""
    t1 = np.array([0.5 - 0.25j])
    t2 = np.array([[1.0 + 0.1j], [0.0 + 0.0j]])
    e_ha = 24.1
    w, gam = 656.0, 0.5
    osc = osc_strength(t1, t2, e_ha, w, gam)
    expect = (1.0 + 0.1j) * (0.5 - 0.25j) * \
        (-1.0 / (e_ha * HA_TO_EV_BRIXS - w + 1j * gam))
    assert osc.shape == (2,)
    assert abs(osc[0] - expect) < 1e-15
    assert osc[1] == 0.0
    # literal-constant guard: 27.211, not CODATA 27.211386245988
    assert HA_TO_EV_BRIXS == 27.211
