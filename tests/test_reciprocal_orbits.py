"""Compare cubic leg attenuation to all directed pairs and all three p sources."""

from itertools import product

import numpy as np
import pytest
from scipy.special import spherical_jn, spherical_yn

from atomx.scattering.reciprocal import cubic_k_edge_series


@pytest.fixture
def cluster():
    # Both (3,3,0) and (4,1,1) occur at squared radius 18.
    shell = [v for v in product(range(-4, 5), repeat=3) if np.dot(v, v) == 18]
    xyz = np.array([(0, 0, 0), *shell])
    k = np.array([1.8, 2.7])
    delta = np.array([[0.13, -0.07, 0.01], [0.1, -0.08, 0.02]])
    phases = np.repeat(delta[:, None], len(xyz), axis=1)
    phases[:, 0, 1] = [0.0, 0.12]
    return xyz, k, phases


def angular_integral(legs, k):
    """Project the outgoing addition kernel directly on real s, p, d functions."""
    # Degree <= 2 + 2 + 4. Nine azimuths remove nonzero Fourier modes
    # exactly and five Gauss nodes integrate the remaining polynomial.
    z, w = np.polynomial.legendre.leggauss(5)
    z = np.repeat(z, 9)
    phi = np.tile(np.arange(9) * (2 * np.pi / 9), 5)
    x, y = np.sqrt(1 - z**2) * np.array([np.cos(phi), np.sin(phi)])
    harmonics = np.column_stack(
        [np.ones_like(z), x, y, z, x * y, y * z, z * x, x**2 - y**2, 3 * z**2 - 1]
    )
    harmonics *= np.sqrt(np.repeat(w, 9)[:, None])
    harmonics /= np.linalg.norm(harmonics, axis=0)
    ell = np.repeat([0, 1, 2], [1, 3, 5])
    phase = 1j ** (ell[:, None] - ell)
    project = harmonics[:, :, None] * harmonics[:, None, :] * phase
    length = np.linalg.norm(legs, axis=1)
    cosine = (legs @ np.array([x, y, z])) / length[:, None]
    polynomials = np.polynomial.legendre.legvander(cosine, 4)
    rank = np.arange(5)
    for wave in k:
        kr = wave * length[:, None]
        h = spherical_jn(rank, kr) + 1j * spherical_yn(rank, kr)
        kernel = polynomials @ ((2 * rank + 1) * 1j**rank * h)[:, :, None]
        yield (kernel[..., 0] @ project.reshape(len(z), -1)).reshape(-1, 9, 9)


def dense_returns(xyz, k, phases, component):
    """No leg folding, polarization reduction, reciprocity or t-matrix balancing."""
    n = phases.shape[-1] ** 2
    size = len(xyz) * n
    receiver, emitter = np.where(~np.eye(len(xyz), dtype=bool))
    legs = xyz[receiver] - xyz[emitter]
    scale = component(np.abs(legs), axis=1)
    pairs = np.zeros((len(xyz), len(xyz), n, n), complex)
    single, full = np.empty((2, len(k)))
    p = slice(1, 4)
    for i, blocks in enumerate(angular_integral(legs, k)):
        pairs[receiver, emitter] = blocks * np.exp(
            -0.04 * k[i] ** 2 * scale[:, None, None]
        )
        u = pairs.transpose(0, 2, 1, 3).reshape(size, size)
        t = 0.5 * np.expm1(2j * phases[i])
        ut = u * np.repeat(t, [1, 3, 5], axis=1).ravel()
        phase = np.exp(2j * phases[i, 0, 1])
        y = np.linalg.solve(np.eye(size) - ut, u[:, p])
        single[i] = (phase * np.trace(ut[p] @ u[:, p])).real / 3
        full[i] = (phase * np.trace(ut[p] @ y)).real / 3
    return single, full


def test_equal_length_directions_against_dense_returns(cluster):
    xyz, k, phases = cluster

    def transmission(column):
        def factor(wave, reps):
            np.testing.assert_array_equal(wave, k[:, None])
            assert reps.shape[1] == 3
            assert np.all(reps >= 0) and np.all(np.diff(reps, axis=1) >= 0)
            rows = set(map(tuple, reps))
            assert len(rows) == len(reps)
            assert {(0, 3, 3), (1, 1, 4)} <= rows
            assert (0, 0, 0) not in rows
            return np.exp(-0.04 * wave**2 * reps[:, column])

        return factor

    cases = cubic_k_edge_series(
        xyz + [4, -3, 2], k, phases, orbit_factors=[transmission(-1), transmission(0)]
    )
    for case, component in zip(cases, [np.max, np.min], strict=True):
        reference = dense_returns(*cluster, component)
        np.testing.assert_allclose(
            [case.single, case.full], reference, atol=1e-12, rtol=0
        )
        assert np.max(case.residual) < 1e-12
    assert np.max(np.abs(cases[0].single - cases[1].single)) > 1e-6
    assert np.max(np.abs(cases[0].full - cases[1].full)) > 1e-6


def test_orbit_scan_requires_one_nonempty_callable_sequence(cluster):
    def factor(wave, reps):
        return np.ones((len(wave), len(reps)))

    with pytest.raises(ValueError, match="exactly one"):
        cubic_k_edge_series(*cluster)
    with pytest.raises(ValueError, match="exactly one"):
        cubic_k_edge_series(*cluster, leg_factors=[factor], orbit_factors=[factor])
    for invalid in ([], [factor, None]):
        with pytest.raises(ValueError, match="nonempty"):
            cubic_k_edge_series(*cluster, orbit_factors=invalid)


@pytest.mark.parametrize("value", [np.nan, np.inf, -0.01, 1.01, 0.1j, "0.5"])
def test_reject_invalid_orbit_weights(cluster, value):
    def invalid(wave, reps):
        return np.full((len(wave), len(reps)), value)

    with pytest.raises(ValueError, match="attenuation"):
        cubic_k_edge_series(*cluster, orbit_factors=[invalid])


def test_reject_broadcastable_orbit_weights(cluster):
    with pytest.raises(ValueError, match="attenuation"):
        cubic_k_edge_series(
            *cluster, orbit_factors=[lambda wave, reps: np.ones((1, len(reps)))]
        )
