"""Correlated path damping against explicit resolvent orders and pair limits."""

from itertools import product

import numpy as np
import pytest
from scipy.special import spherical_jn, spherical_yn

from atomx.scattering.closed_paths import closed_paths
from atomx.scattering.debye import correlated_debye_msrd
from atomx.scattering.real_space import _propagators, k_edge_chi


@pytest.mark.parametrize("max_legs", [4, 6])
def test_closed_path_terms_match_resolvent_orders(max_legs):
    # Square, with geometrically equivalent paths that see *different* phases.
    xyz = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.0], [1.5, 1.5, 0.0]])
    p = np.array([2.3, 3.8, 5.0])
    d = np.random.default_rng(700).uniform(-0.4, 0.4, (len(p), len(xyz), 3))
    decay = np.array([0.0, 0.12, 0.33])
    temperature = 159.0

    def factor(k, distance):
        return np.exp(
            -decay[:, None] * distance
            - k**2 * correlated_debye_msrd(distance, temperature_K=temperature)
        )

    result = closed_paths(
        xyz, p, d, decay, temperature_K=temperature, max_legs=max_legs, half_length_A=7
    )
    np.testing.assert_array_equal(result["count"], [3, 6, 21, 60, 183][: max_legs - 1])
    np.testing.assert_allclose(
        result["exact"][0],
        k_edge_chi(xyz, p, d, leg_factor=factor).single,
        atol=1e-12,
        rtol=0,
    )
    idx = slice(1, 4)
    for i, u in enumerate(
        _propagators(xyz, p, 2, np.arange(36), None, leg_factor=factor)
    ):
        t = np.repeat(0.5 * np.expm1(2j * d[i]), [1, 3, 5], axis=1).ravel()
        wave = u[:, idx]
        for j in range(max_legs - 1):
            wave = (u * t) @ wave
            chi = (np.exp(2j * d[i, 0, 1]) * np.trace(wave[idx, :])).real / 3
            np.testing.assert_allclose(result["leg"][j, i], chi, atol=1e-12, rtol=0)
    assert np.max(abs(result["exact"][1] - result["leg"][1])) > 1e-6


def test_return_to_center_reuses_the_same_displacement():
    p = np.array([2.0, 3.2, 4.0])
    xyz = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    d = np.broadcast_to([[0.0, 0.37], [0.56, 0.0]], (len(p), 2, 2))
    result = closed_paths(xyz, p, d, 0.1, half_length_A=4)
    np.testing.assert_array_equal(result["count"], [1, 0, 1])
    msrd = correlated_debye_msrd(2.0)
    t0, t1 = 0.5 * np.expm1(2j * np.array([0.37, 0.56]))
    h = spherical_jn(1, 2 * p) + 1j * spherical_yn(1, 2 * p)
    repeat = (np.exp(0.74j) * t0 * (3 * t1 * h**2) ** 2).real / 3
    np.testing.assert_allclose(
        result["exact"][2], repeat * np.exp(-0.8 - 8 * p**2 * msrd), atol=1e-14, rtol=0
    )
    np.testing.assert_allclose(
        result["leg"][2], repeat * np.exp(-0.8 - 4 * p**2 * msrd), atol=1e-14, rtol=0
    )
    shorter = closed_paths(xyz, p, d, 0.1, half_length_A=3.99)
    np.testing.assert_array_equal(shorter["count"], [1, 0, 0])


def test_fcc_path_counts_and_phase_types():
    points = sorted(
        [
            q
            for q in product(range(-3, 4), repeat=3)
            if sum(q) % 2 == 0 and np.linalg.norm(q) * 1.8075 < 6
        ],
        key=np.linalg.norm,
    )
    xyz = 1.8075 * np.array(points)
    d = np.broadcast_to([0.16, -0.21], (1, len(xyz), 2)).copy()
    for n, counts in ((13, [12, 132, 336]), (79, [54, 444, 540])):
        res = closed_paths(xyz[:n], [4.0], d[:, :n], 0.0)
        np.testing.assert_array_equal(res["count"], counts)
        assert np.all(res["classes"] < res["count"])
        np.testing.assert_allclose(res["leg"][0], res["exact"][0], atol=1e-14, rtol=0)
    d[0, 1, 0] += 0.3
    asym = closed_paths(xyz, [4.0], d, 0.0)
    assert asym["classes"][0] > res["classes"][0]


def test_path_input_contract():
    xyz = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    d = np.zeros((1, 2, 2))
    result = closed_paths(xyz, [2.0], d, 0.0, half_length_A=0.99)
    np.testing.assert_array_equal(result["count"], [0, 0, 0])
    for limit in (1, 7, 3.5):
        with pytest.raises(ValueError):
            closed_paths(xyz, [2.0], d, 0, max_legs=limit)
    for decay in (-0.1, [0.0, 1.0], 1j):
        with pytest.raises(ValueError):
            closed_paths(xyz, [2.0], d, decay)
    with pytest.raises(ValueError):
        closed_paths(xyz, [2.0], d.astype(complex), 0.0)


def test_equilateral_triangle_correlated_three_leg_factor():
    # For each vertex |d half_length / d x_i|^2 = 3/4. Uniform pair
    # covariance then gives var(half_length) = (1/2) * (9/4) * pair.
    xyz = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, np.sqrt(3.0), 0.0]])
    p = np.array([2.2, 3.1])
    d = np.broadcast_to([0.25, 0.4, -0.05], (2, 3, 3))
    result = closed_paths(xyz, p, d, 0.0)
    pair = correlated_debye_msrd(2.0)
    assert result["count"][1] == 2 and np.min(abs(result["leg"][1])) > 1e-6
    np.testing.assert_allclose(
        result["exact"][1],
        result["leg"][1] * np.exp(0.75 * p**2 * pair),
        atol=1e-13,
        rtol=0,
    )
