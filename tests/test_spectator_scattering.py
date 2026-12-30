"""Independent full-space resolvent and dipole phase gates."""

import numpy as np
import pytest

from atomx.embedding.charge_transfer_multiplet import (
    BlockParameters,
    cubic_crystal_field,
    dipole_cubic,
)
from atomx.embedding.cluster_band_rixs import (
    SpectatorInputs,
    core_dipole_source,
    ct_spectator_inputs,
    scattering_response,
    spectator_amplitudes,
)


def test_scattering_complex_resolvent():
    rng = np.random.default_rng(42)

    def rand(*shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    eps = np.array([0.0, 0.2, 0.9, 1.3])
    ec = np.array([-2.0, 1.0, 1.7])
    inp = SpectatorInputs(ec, np.eye(3), rand(3), rand(2, 3), np.ones(2), -0.5)
    u = rand(4, 2)
    v = np.array([[-0.7, 0.1j], [-0.1j, -0.2]])
    d = u @ v @ u.conj().T
    source = rand(4, 3)
    z = 1.1 + inp.e_g + 0.2j
    free = source / (z - eps[:, None] - ec)
    born = free + (d @ free) / (z - eps[:, None] - ec)
    h = np.kron(np.diag(eps) + d, np.eye(3)) + np.kron(np.eye(4), np.diag(ec))
    exact = np.linalg.solve(z * np.eye(12) - h, source.ravel()).reshape(4, 3)
    for order, psi in ((0, free), (1, born), (None, exact)):
        mu, a = scattering_response(inp, 1.1, eps, source, 0.2, u, v, order=order)
        np.testing.assert_allclose(a, psi @ inp.dip2_fm.T, atol=1e-11, rtol=0)
        np.testing.assert_allclose(
            mu, -np.vdot(source, psi).imag / np.pi, atol=1e-11, rtol=0
        )
    np.testing.assert_allclose(mu, 0.2 * np.linalg.norm(exact) ** 2 / np.pi, atol=1e-11)
    p = rand(4)
    _, a = scattering_response(inp, 1.1, eps, p[:, None] * inp.overlap_g, 0.2, u, 0 * v)
    np.testing.assert_allclose(
        a, spectator_amplitudes(inp, 1.1 + inp.e_g, eps, p, 0.2), atol=1e-12
    )
    with pytest.raises(ValueError):
        scattering_response(inp, 1.1, eps, source, 0.2, u, v * 1j)


def test_core_dipole_fermion_phases():
    pars = BlockParameters(
        h_d=cubic_crystal_field(1.0), F0dd=0.0, F2dd=0.0, F4dd=0.0, zeta_d=0.1
    )
    inp, sec = ct_spectator_inputs(1, pars, pars)
    band = np.array([[1, 2j, 3.0, 4.0, -1j]])
    for spin in (0, 1):
        actual = core_dipole_source(inp, sec, band, 0, spin) @ inp.evecs_c.T
        expected = np.zeros(len(sec["st_c"]), complex)
        for i, s in enumerate(sec["st_c"]):
            for (d, p, q), v in dipole_cubic().items():
                if d % 2 == spin and q == 0 and not s & (1 << p):
                    j = sec["st_g"].index(s | (1 << p))
                    expected[i] += (
                        (-1) ** (s % (1 << p)).bit_count()
                        * v
                        * sec["g"][j]
                        * band[0, d // 2]
                    )
        assert np.linalg.norm(expected) > 0
        np.testing.assert_allclose(actual[0], expected, atol=1e-12)


def test_projected_difference_and_lattice_phase():
    from atomx.embedding.abacus_hr import projected_core_difference

    k = np.zeros((4, 3))
    k[:, 0] = np.arange(4) / 4
    h = np.tile(np.diag([-10.0, 2.0, 3.0]), (4, 1, 1)).astype(complex)
    hc = h + 1.33 * np.eye(3)
    hc[:, 1, 1] -= 0.41
    hc[:, 1, 2] = 0.27j * np.exp(2j * np.pi * k[:, 0])
    hc[:, 2, 1] = hc[:, 1, 2].conj()
    sites = [([0, 0, 0], np.eye(3)[:, 1:2]), ([1, 0, 0], np.eye(3)[:, 2:])]
    for shift in (0, 4.5):
        v, _, offset = projected_core_difference(
            h, hc + shift * np.eye(3), k, sites, reference_band=0
        )
        np.testing.assert_allclose(v, [[-0.41, 0.27j], [-0.27j, 0]], atol=1e-13)
        assert offset == pytest.approx(1.33 + shift)
    with pytest.raises(ValueError, match="aliased"):
        projected_core_difference(h, hc, k, sites + sites, reference_band=0)


def test_channel_batch_vs_general_sources():
    from atomx.embedding.cluster_band_rixs import channel_response

    rng = np.random.default_rng(91)

    def rand(*shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    inp = SpectatorInputs(
        np.array([1.0, 0.1, 0.5]), np.eye(3), rand(3), rand(2, 3), np.ones(2), 0.34
    )
    u, c = rand(6, 2), rand(4, 2, 3)
    v = np.array([[-0.3, 0.1j], [-0.1j, 0.5]])
    eps = np.arange(6.0)
    cases = [(order, order, v) for order in (0, 1, None)]
    values = list(channel_response(inp, 0.7, eps, c, 0.5, u, cases))
    assert len(values) == 12
    for order, i, mu, amp in values:
        ref, x = scattering_response(inp, 0.7, eps, u @ c[i], 0.5, u, v, order=order)
        np.testing.assert_allclose(amp, x, atol=1e-12, rtol=0)
        assert mu == pytest.approx(ref, abs=1e-12)
