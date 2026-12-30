"""Internal gates for band_bse primitives.

Gate 4 is the normalization pin: with W=0 and V=0 the excitonic epsilon2
must equal band_optics.ip_epsilon2 (length gauge) on the same transitions.
"""

import numpy as np

from atomx.embedding.band_bse import (
    coulomb,
    exciton_epsilon2,
    g_sphere,
    screen_w,
    static_chi0,
    transition_density,
)
from atomx.embedding.band_optics import ip_epsilon2, velocity_matrix


def _grid(n):
    return np.array([[[i, j, k] for k in range(-n, n + 1)]
                     for j in range(-n, n + 1) for i in range(-n, n + 1)]
                    ).reshape(-1, 3)


def test_transition_density_selection():
    """Single plane-wave states on a common G grid: rho(G) = c*_c(G0+G)
    c_v(G1), nonzero only at G = G0 - G1, with exact coefficient product."""
    fft_n = np.array([8, 8, 8])
    g0, g1 = np.array([1, -1, 2]), np.array([2, 0, -1])
    cc, cv = 0.6 + 0.2j, -0.4 + 0.7j
    gk = np.array([g0, g1])
    c_c = np.array([[cc, 0.0 + 0.0j]])   # state c lives at G0
    c_v = np.array([[0.0 + 0.0j, cv]])   # state v lives at G1
    gl = np.array([g0 - g1, [0, 0, 0], [1, 1, 1]])
    rho = transition_density(c_c, c_v, gk, fft_n, 500.0, gl)
    expect = np.conj(cc) * cv
    assert rho.shape == (1, 1, 3)
    assert abs(rho[0, 0, 0] - expect) < 1e-12
    assert abs(rho[0, 0, 1]) < 1e-12
    assert abs(rho[0, 0, 2]) < 1e-12


def test_transition_density_completeness():
    """Against the direct G-space sum rho(G) = sum_G' c*_c(G'+G) c_v(G')
    (no aliasing for |G| small enough that G'+G stays in the coefficient
    grid)."""
    rng = np.random.default_rng(5)
    fft_n = np.array([6, 6, 6])
    g = _grid(2)
    c_c = rng.normal(size=(2, len(g))) + 1j * rng.normal(size=(2, len(g)))
    c_v = rng.normal(size=(3, len(g))) + 1j * rng.normal(size=(3, len(g)))
    vol = 317.0
    gdict = {tuple(gi): n for n, gi in enumerate(g)}
    g_list = _grid(1)  # small targets, no aliasing
    rho = transition_density(c_c, c_v, g, fft_n, vol, g_list)
    direct = np.zeros((2, 3, len(g_list)), dtype=np.complex128)
    for gi, gt in enumerate(g_list):
        for gj, _cj in gdict.items():
            key = (gj[0] + gt[0], gj[1] + gt[1], gj[2] + gt[2])
            if key in gdict:
                direct[:, :, gi] += np.conj(c_c[:, gdict[key]])[:, None] \
                    * c_v[:, gdict[gj]][None, :]
    assert np.max(np.abs(rho - direct)) < 1e-10


def test_static_chi0_single_transition():
    rho = np.array([[1.0 + 0.0j, 0.5 - 0.25j]])  # (1, 2)
    de = np.array([-2.0])  # eps_v - eps_c
    vol = 200.0
    chi = static_chi0(rho, de, vol, spin=2)
    expect = (2.0 / vol) * np.conj(rho).T @ rho / (-2.0)
    assert np.max(np.abs(chi - expect)) < 1e-15


def test_screen_w_no_screening():
    v = np.array([4.0, 1.0])
    chi0 = np.zeros((2, 2))
    w = screen_w(chi0, v)
    assert np.max(np.abs(w - np.diag(v))) < 1e-15


def test_exciton_epsilon2_reduces_to_ipa():
    """W=0, V=0: excitonic epsilon2 == ip_epsilon2 (length gauge)."""
    rng = np.random.default_rng(9)
    nk, nbv, nbc = 3, 2, 2
    nb = nbv + nbc
    g = _grid(1)
    eig_ha = np.zeros((nk, nb))
    occ = np.zeros((nk, nb))
    vels = []
    wk = np.full(nk, 1.0 / nk)
    vol = 400.0
    for i in range(nk):
        q, _ = np.linalg.qr(rng.normal(size=(len(g), nb))
                            + 1j * rng.normal(size=(len(g), nb)))
        bands = q.T  # (nb, ng) orthonormal columns
        gk = g + 0.01 * i  # (ng, 3)
        ev = np.sort(rng.uniform(-2.0, 1.0, size=nb))
        ev[nbv:] += 3.0  # gap
        eig_ha[i] = ev
        occ[i, :nbv] = 2.0
        vels.append(velocity_matrix(bands[nbv:], bands[:nbv], gk))
    pol = np.array([0.0, 0.0, 1.0])
    omega = np.linspace(0.5, 8.0, 40)
    eta = 0.05
    eps2_ipa = ip_epsilon2(eig_ha, occ, wk, vels, pol, omega, eta,
                           volume=vol, spin_deg=2, length_gauge=True,
                           de_floor=0.0)
    # excitonic route: H = diag(de + scissor=0)
    de_t = []
    r_t = []
    for i in range(nk):
        de = (eig_ha[i, nbv:][:, None]
              - eig_ha[i, :nbv][None, :])  # (bc, bv)
        v = vels[i]  # (bc, bv, 3)
        rv = np.einsum("cbp,p->cb", v, pol) / de
        # fold the k-point weight into the oscillator strength:
        # |sum_t A_S(t) sqrt(w_k) r_t|^2 carries w_k like ip_epsilon2
        de_t.extend(de.ravel())
        r_t.extend(np.sqrt(wk[i]) * rv.ravel())
    de_t = np.array(de_t)
    r_t = np.array(r_t)
    evals, evecs = np.linalg.eigh(np.diag(de_t))
    eps2_exc = exciton_epsilon2(evals, evecs, de_t, r_t, omega, eta,
                                pre=4.0 * np.pi**2 * 2.0 / vol)
    assert np.max(np.abs(eps2_exc - eps2_ipa) /
                  np.maximum(np.abs(eps2_ipa), 1e-12)) < 1e-9


def test_g_sphere_and_coulomb():
    rec = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    gs, qgs = g_sphere(rec, np.zeros(3), 1.1)
    # G=0 plus the 6 axis vectors of length 1.0
    assert len(gs) == 7
    v = coulomb(np.array([[0.5, 0.0, 0.0]]))
    assert abs(v[0] - 4.0 * np.pi / 0.25) < 1e-12


def test_g_sphere_skew_cell():
    """Large integer coefficients can cancel in a skew reciprocal cell."""
    rec = np.array([[1.0, 0.0, 0.0], [1.0, 0.25, 0.0], [0.0, 0.0, 1.5]])
    q = np.array([0.13, -0.05, 0.12])
    # Cartesian y bounds |j| by 4, then x bounds |i+j| by 1; k must be 0.
    grid = np.indices((17, 17, 17)).reshape(3, -1).T - 8
    expected = grid[np.linalg.norm(grid @ rec + q, axis=1) <= 1.0 + 1e-12]

    gs, qgs = g_sphere(rec, q, 1.0)
    assert gs.dtype == np.int64
    np.testing.assert_array_equal(gs, expected)
    np.testing.assert_allclose(qgs, expected @ rec + q, rtol=0, atol=1e-14)


def test_g_sphere_reciprocal_shift():
    rec = np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
    q = np.array([0.25, -0.125, 0.0])
    shift = np.array([5, -4, 2])
    gs, qgs = g_sphere(rec, q, 1.0)
    shifted, shifted_qgs = g_sphere(rec, q + shift @ rec, 1.0)
    np.testing.assert_array_equal(shifted, gs - shift)
    np.testing.assert_allclose(shifted_qgs, qgs, rtol=0, atol=1e-14)


def test_g_sphere_inclusive_cutoff():
    rec = np.diag([1.0, 1.0 + 1e-12, 1.0 + 2e-12])
    for gmax in (1.0, np.float32(1.0)):
        gs, qgs = g_sphere(rec, np.array([4.0, 0.0, 0.0]), gmax)
        assert qgs.dtype == np.float64
        np.testing.assert_array_equal(gs, [
            [-5, 0, 0], [-4, -1, 0], [-4, 0, 0], [-4, 1, 0], [-3, 0, 0],
        ])


def test_g_sphere_empty():
    gs, qgs = g_sphere(np.eye(3), np.array([0.5, 0.0, 0.0]), 0.1)
    assert gs.shape == qgs.shape == (0, 3)
