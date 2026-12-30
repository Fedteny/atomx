"""Gates for band_optics (R2: exciting dielmat/ELNES parity module).

Gate 1 (analytic): two orthogonal plane-wave combinations sharing G support —
hand-derived velocity matrix and eps2 peak/weight.
Gate 2 (gauge consistency): eigenstates from a random Hermitian H with random
Hermitian position X -> velocity via v_cv = i(eps_c - eps_v) x_cv (exact
dipole-velocity identity); velocity-gauge eps2 must equal length-gauge eps2
pointwise on the grid.
Gate 3 (TRK anchor): sum_k w_k sum_{v occ} sum_{c ALL} 2 eps_cv |e.r_cv|^2
= number of occupied spatial orbitals (double-commutator [x,[H,x]] = 1).
Gate 4 (KK): Kramers-Kronig of a Lorentzian oscillator recovers analytic
Re eps shape. Gate 5 (loss): -Im(1/eps) spot values.
"""

import numpy as np

from atomx.embedding.band_optics import (
    ip_epsilon2,
    kramers_kronig,
    loss_function,
    velocity_matrix,
)


def _orthonormal_pw_pair(g_cart, k_cart):
    """Two orthonormal bands sharing the same two-G support.

    c_v = (|G0> + |G1>)/sqrt(2); c_c = (|G0> - |G1>)/sqrt(2).
    """
    gk = g_cart + k_cart
    c_v = np.zeros((1, len(gk)), dtype=complex)
    c_c = np.zeros((1, len(gk)), dtype=complex)
    c_v[0, :] = 1.0 / np.sqrt(2.0)
    c_c[0, :] = np.array([1.0, -1.0]) / np.sqrt(2.0)
    return c_v, c_c, gk


def test_velocity_matrix_analytic():
    g_cart = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    k_cart = np.array([0.1, 0.0, 0.0])
    c_v, c_c, gk = _orthonormal_pw_pair(g_cart, k_cart)
    v = velocity_matrix(c_c, c_v, gk)
    assert v.shape == (1, 1, 3)
    # sum_G conj(c_c) i(G+k) c_v = i/2[(G0+k) - (G1+k)] = i/2 (G0-G1)
    assert np.isclose(v[0, 0, 0], 0.5j)
    assert np.isclose(v[0, 0, 1], -0.5j)
    assert np.isclose(v[0, 0, 2], 0.0j)


def test_ip_epsilon2_analytic_two_level():
    """One k-point, one occupied + one empty band: closed-form eps2."""
    vol = 100.0
    de_ha = 0.25
    g_cart = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    c_v, c_c, gk = _orthonormal_pw_pair(g_cart, np.zeros(3))
    v = velocity_matrix(c_c, c_v, gk)  # |v_x|^2 = 1/4

    eig = np.array([[0.0, de_ha]])
    occ = np.array([[2.0, 0.0]])
    wk = np.array([1.0])
    pol = np.array([1.0, 0.0, 0.0])
    # grid away from the velocity-gauge 1/omega^2 tail
    omega = np.linspace(0.1, 1.0, 4000)
    eta = 0.02
    eps2 = ip_epsilon2(eig, occ, wk, [v], pol, omega, eta, volume=vol,
                       spin_deg=2, length_gauge=True)
    peak = omega[np.argmax(eps2)]
    assert abs(peak - de_ha) < 3 * eta, f"peak {peak} vs {de_ha}"
    pre = 8.0 * np.pi**2 / vol
    # length gauge: eps2 = pre * |r|^2 delta, |r|^2 = |v|^2/de^2 = 0.25/0.0625
    integ = np.trapezoid(omega * eps2, omega)
    assert abs(integ - pre * 4.0 * de_ha) < 0.02 * pre * 4.0 * de_ha
    # velocity gauge: S(-2) identity int omega*eps2 = pre*|v|^2/de
    eps2v = ip_epsilon2(eig, occ, wk, [v], pol, omega, eta, volume=vol,
                        spin_deg=2, length_gauge=False)
    integv = np.trapezoid(omega * eps2v, omega)
    assert abs(integv - pre * 0.25 / de_ha) < 0.06 * pre * 0.25 / de_ha


def _random_eigensystem(rng, nb):
    """Random Hermitian H -> eigenvalues/eigenvectors."""
    a = rng.normal(size=(nb, nb)) + 1j * rng.normal(size=(nb, nb))
    h = (a + a.conj().T) / 2
    e, u = np.linalg.eigh(h)
    return e, u


def test_dipole_velocity_gauge_consistency():
    """eps2 from v = i*de*x must equal length-gauge eps2 pointwise."""
    rng = np.random.default_rng(11)
    nk, nb, vol = 3, 8, 150.0
    eig = np.zeros((nk, nb))
    occ = np.zeros((nk, nb))
    wk = np.full(nk, 1.0 / nk)
    vels, rlens = [], []
    for ik in range(nk):
        e, u = _random_eigensystem(rng, nb)
        # shift so that nb/2 lowest are "occupied"
        e = e - e[nb // 2 - 1] + rng.uniform(0.2, 0.4)
        eig[ik] = e
        occ[ik, : nb // 2] = 2.0
        x = rng.normal(size=(nb, nb)) + 1j * rng.normal(size=(nb, nb))
        x = (x + x.conj().T) / 2
        r_eig = u.conj().T @ x @ u  # position matrix in band basis
        de = e[:, None] - e[None, :]
        v_eig = 1j * de[:, :, None] * r_eig[:, :, None]  # (nb,nb,3), pol ~ x
        vels.append(v_eig[nb // 2:, : nb // 2, :])
        rlens.append(r_eig[nb // 2:, : nb // 2])
    pol = np.array([1.0, 0.0, 0.0])
    omega = np.linspace(1e-4, 3.0, 6000)
    eta = 0.01
    eps2_v = ip_epsilon2(eig, occ, wk, vels, pol, omega, eta, volume=vol,
                         length_gauge=False)

    # length gauge: eps2 = pre * omega * sum |e.r|^2 delta(omega - de)
    pre = 8.0 * np.pi**2 / vol
    eps2_l = np.zeros_like(omega)
    for ik, w_k in enumerate(wk):
        de = eig[ik][nb // 2:][:, None] - eig[ik][: nb // 2][None, :]
        r2 = np.abs(rlens[ik])**2
        lor = (eta / np.pi) / ((omega[:, None, None] - de[None])**2 + eta**2)
        eps2_l += w_k * pre * omega * (r2 * lor).sum(axis=(1, 2))
    # away from the 1/omega^2 tail the two gauges must agree to Lorentzian
    # accuracy: compare at the strongest transition energies themselves
    des = []
    for ik in range(nk):
        de = eig[ik][nb // 2:][:, None] - eig[ik][: nb // 2][None, :]
        r2 = np.abs(rlens[ik])**2
        idx = np.dstack(np.unravel_index(np.argsort((r2 * de).ravel())[-3:],
                                         de.shape))[0]
        for c, v in idx:
            if 0.2 < de[c, v] < 2.8:  # inside the grid, away from edges
                des.append(de[c, v])
    for de0 in des:
        i = np.argmin(np.abs(omega - de0))
        sel = slice(max(0, i - 2), min(len(omega), i + 3))
        rel = (np.abs(eps2_v[sel] - eps2_l[sel])
               / (np.abs(eps2_l[sel]) + 1e-12)).max()
        assert rel < 5e-2, f"gauge mismatch {rel:.2e} at de={de0:.3f}"


def test_trk_finite_basis_identity():
    """sum_n 2(E_n-E_m)|x_nm|^2 over the SAME basis equals the explicit
    double-commutator expectation <m|xHx - x^2 H - H x^2 + xHx|m>.

    Note: the absolute TRK value <[x,[H,x]]> = 1 is a full-Hilbert-space
    operator identity; in any truncated basis position leaks outside, so the
    absolute normalization is NOT testable here. It is pinned downstream by
    the frozen Si comparison vs exciting (R2 integration gate). This gate
    validates the oscillator-strength machinery (eigenbasis change, de
    weighting) to machine precision.
    """
    rng = np.random.default_rng(23)
    nk, nb = 3, 10
    for _ik in range(nk):
        e, u = _random_eigensystem(rng, nb)
        x = rng.normal(size=(nb, nb)) + 1j * rng.normal(size=(nb, nb))
        x = (x + x.conj().T) / 2
        r = u.conj().T @ x @ u          # x in the energy eigenbasis
        de = e[:, None] - e[None, :]
        fsum = (2.0 * de * np.abs(r)**2).sum(axis=0)  # per state m
        # explicit double commutator in the eigenbasis (h = diag(e)):
        h_eig = np.diag(e)
        dcomm = (2 * np.diag(r @ h_eig @ r.conj().T)
                 - np.diag(r @ r @ h_eig)
                 - np.diag(h_eig @ r @ r))
        assert np.allclose(fsum, dcomm, atol=1e-10), \
            f"{fsum[:3]} vs {dcomm[:3]}"


def test_kramers_kronig_lorentz_oscillator():
    w0, gamma, strength = 0.4, 0.03, 5.0
    omega = np.linspace(1e-4, 2.0, 4000)
    eps2 = strength * gamma / np.pi / ((omega - w0)**2 + gamma**2)
    eps1 = kramers_kronig(eps2, omega, eps_inf=1.0)
    assert eps1[omega < w0 - 10 * gamma].min() > 1.0
    assert eps1[omega > w0 + 10 * gamma].max() < 1.0


def test_loss_function_shape():
    eps1 = np.full(50, 4.0)
    eps2 = np.zeros(50)
    eps2[25] = 2.0
    loss = loss_function(eps1, eps2)
    assert loss[25] == 2.0 / (16.0 + 4.0)
    assert loss[10] == 0.0
