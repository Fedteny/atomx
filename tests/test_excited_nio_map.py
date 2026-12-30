"""Independent full-space controls for incident-energy dependent maps."""

import numpy as np
import pytest

from atomx.embedding.cluster_band_rixs import SpectatorInputs
from scripts.excited_nio_map import _check_anchor, _loss_bins, response_row


@pytest.mark.parametrize("absolute", [-1.5, 0.4, 3.0])
def test_incident_response_against_dense_product_space(absolute):
    rng = np.random.default_rng(75)

    def rand(*shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    eps = np.array([-0.25, 0.0, 0.75, 1.0])
    ec = np.array([0.3, 0.8, 1.55])
    eg = -0.8
    dd = np.array([0.5, 1.25])
    gamma = 0.4
    inp = SpectatorInputs(ec, np.eye(3), rand(3), rand(6, 3), np.tile(dd + eg, 3), eg)
    u = rand(4, 2) / 2
    coeff = rand(4, 2, 3)
    v = np.array([[-0.2, 0.18j], [-0.18j, 0.3]])
    onsite = np.diag(np.diag(v))
    cases = [
        ("free", 0, v),
        ("born", 1, v),
        ("onsite", None, onsite),
        ("full", None, v),
    ]
    edges = np.arange(0.25, 2.26, 0.25)
    bins = _loss_bins(eps, dd, edges)
    xas, norm, kh = response_row(
        inp, absolute, eps, coeff, gamma, u, cases, 2, bins, len(edges) - 1
    )
    energies = (eps[:, None] + dd).ravel()
    z = absolute + 1j * gamma
    free = z * np.eye(12) - np.diag((eps[:, None] + ec).ravel())
    born_quadratic = 0.0
    for j, (_, order, potential) in enumerate(cases):
        scattering = np.kron(u @ potential @ u.conj().T, np.eye(3))
        expected = np.zeros(len(edges) - 1)
        expect_xas = expect_norm = 0.0
        for c in coeff:
            source = (u @ c).ravel()
            if order is None:
                psi = np.linalg.solve(free - scattering, source)
            else:
                psi = np.linalg.solve(free, source)
                if order == 1:
                    first = np.linalg.solve(free, scattering @ psi)
                    born_quadratic += gamma * np.vdot(first, first).real / np.pi
                    psi += first
            expect_xas -= np.vdot(source, psi).imag / np.pi
            expect_norm += gamma * np.vdot(psi, psi).real / np.pi
            for dipole in np.split(inp.dip2_fm, 3):
                intensity = abs(np.kron(np.eye(4), dipole) @ psi) ** 2
                expected += np.histogram(energies, bins=edges, weights=intensity)[0]
        np.testing.assert_allclose(xas[j], expect_xas / 2, rtol=1e-12)
        np.testing.assert_allclose(norm[j], expect_norm / 2, rtol=1e-12)
        np.testing.assert_allclose(kh[j], expected / 2, rtol=1e-12)
    assert born_quadratic > 1e-3
    np.testing.assert_allclose(norm[1] - xas[1], born_quadratic / 2, rtol=1e-12)
    assert np.linalg.norm(kh[2] - kh[3]) > 1e-3


def test_reject_incomplete_grid_and_wrong_anchor_shape():
    with pytest.raises(ValueError, match="loss bins"):
        _loss_bins(np.array([1.0]), np.array([0.0, 2.0]), np.array([0.0, 1.0]))
    reference = {"full_xas": 0.2, "full_hist": np.array([0.1, 0.2])}
    with pytest.raises(ValueError, match="KH row"):
        _check_anchor(
            reference, [("full", None, np.eye(1))], [0.2], np.array([[0.2, 0.1]])
        )
