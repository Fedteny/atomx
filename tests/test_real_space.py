"""Scattering oracles independent of the Gaunt translation formula."""

from itertools import islice, product

import numpy as np
import pytest
from scipy.special import spherical_jn, spherical_yn

from atomx.angular.spinor_harmonics import _Y
from atomx.scattering import real_space as rs
from atomx.scattering.real_space import k_edge_chi, spherical_phases


def test_two_centers_p_to_s_round_trips():
    # Only p at absorber, s at neighbor. In the bond frame only m=0 scatters.
    k = np.array([0.91, 1.4, 2.0])
    delta = np.array([[0.0, 0.3], [0.51, 0.0]])
    phases = np.broadcast_to(delta, (len(k), 2, 2))
    result = k_edge_chi([[1, 1, 1], [2, -1, 3]], k, phases)
    t0, t1 = np.expm1(2j * np.array([0.3, 0.51])) / 2
    h1 = spherical_jn(1, 3 * k) + 1j * spherical_yn(1, 3 * k)
    loop = 3 * t1 * h1**2
    np.testing.assert_allclose(
        result.single, (np.exp(0.6j) * loop / 3).real, atol=2e-14, rtol=0
    )
    np.testing.assert_allclose(
        result.full,
        (np.exp(0.6j) * loop / (1 - t0 * loop) / 3).real,
        atol=2e-14,
        rtol=0,
    )
    assert np.linalg.norm(result.full - result.single) > 1e-4


def test_plane_wave_integral():
    # Project outgoing waves on a small sphere at each receiver, and then
    # solve for driven waves, averaging intensities over incidence directions.
    xyz = np.array([[0.0, 0.0, 0.0], [2.1, 0.8, 0.2], [0.5, -1.2, 0.71]])
    k = 2.3
    d = np.array([[0.25, 0.31, -0.07], [0.05, -0.13, 0.17], [0.09, 0.61, -0.24]])
    l, m = np.array([(l, m) for l in range(3) for m in range(-l, l + 1)]).T
    z, weights = np.polynomial.legendre.leggauss(24)
    z = np.repeat(z, 48)
    phi = np.tile(np.arange(48) * np.pi / 24, 24)
    xy = np.sqrt(1 - z**2) * np.exp(1j * phi)
    dirs = np.stack([xy.real, xy.imag, z], axis=1)
    w = np.repeat(weights, 48) * np.pi / 24
    y = _Y(l[:, None], m[:, None], np.arccos(z), phi)
    radius = 0.31
    u = np.zeros((3, 9, 3, 9), complex)
    for i, j in product(range(3), repeat=2):
        if i == j:
            continue
        r = xyz[i] - xyz[j] + radius * dirs
        length = np.linalg.norm(r, axis=1)
        y_emit = _Y(
            l[:, None],
            m[:, None],
            np.arccos(r[:, 2] / length),
            np.arctan2(r[:, 1], r[:, 0]),
        )
        h = spherical_jn(l[:, None], k * length) + 1j * spherical_yn(
            l[:, None], k * length
        )
        u[i, :, j, :] = (
            (y.conj() * w) @ (h * y_emit).T / spherical_jn(l[:, None], k * radius)
        )
    beam = (4 * np.pi * 1j ** l[:, None] * y.conj())[None] * np.exp(
        1j * k * xyz @ dirs.T
    )[:, None]
    t = np.expm1(2j * d[:, l].ravel()) / 2
    local = np.linalg.solve(np.eye(27) - u.reshape(27, 27) * t, beam.reshape(27, -1))
    intensity = np.sum(abs(local[1:4]) ** 2 @ w) / (3 * (4 * np.pi) ** 2)
    result = k_edge_chi(xyz, [k], d[None])
    np.testing.assert_allclose(1 + result.full, intensity, atol=1e-11, rtol=0)


def test_cubic_reduction_and_broken_symmetry():
    xyz = np.array(
        [
            [0, 0, 0],
            *[p for p in product((-1, 0, 1), repeat=3) if sum(map(abs, p)) == 2],
        ]
    )
    phases = np.broadcast_to([0.65, -0.19, 0.1, 0.06, -0.015], (2, len(xyz), 5)).copy()
    phases[:, 0, 1] = 0.0
    direct = k_edge_chi(xyz, [3.0, 5.0], phases)
    sym = k_edge_chi(xyz, [3.0, 5.0], phases, cubic=True)
    assert sym.channels < direct.channels
    np.testing.assert_allclose(sym.single, direct.single, atol=1e-12, rtol=0)
    np.testing.assert_allclose(sym.full, direct.full, atol=1e-12, rtol=0)
    phases[0, 1, 1] += 0.1
    with pytest.raises(ValueError, match="cubic"):
        k_edge_chi(xyz, [3.0, 5.0], phases, cubic=True)


def test_direct_projection_uses_signed_complex_ket_and_skips_self():
    # A shared reduced column appears twice on different emitter sites.
    u = np.arange(24).reshape(8, 3) + 1j * np.arange(24, 0, -1).reshape(8, 3)
    rows = np.array([[-1, 3, 4], [5, -1, 7]])
    columns = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]])
    signs = np.array([[1, 0, 1j], [1, -1j, 0], [0, -1, -1]], complex)
    expected = np.array(
        [
            [-1j * u[3, 1] - u[4, 2], u[3, 0] - u[4, 1]],
            [u[5, 0] - u[7, 2], 1j * u[5, 2] - u[7, 1]],
        ]
    )
    np.testing.assert_array_equal(rs._project_orbits(u, rows, columns, signs), expected)


def test_direct_cubic_matrix_with_attenuation_matches_tiled_and_dense():
    xyz = np.array(
        [
            p
            for p in product(range(-2, 3), repeat=3)
            if sum(p) % 2 == 0 and sum(x * x for x in p) <= 4
        ],
        float,
    )
    phases = np.zeros((1, len(xyz), 5))
    reps, basis = rs._cubic_z_basis(xyz, phases, rs._lm(4))
    assert set(basis.data) == {1, -1, 1j, -1j}
    # Only consume two entries of a large-grid iterator. This exercises
    # production dispatch and keeps the independent dense oracle small.
    k = np.tile([4.1, 5.7], 1024)
    layout = rs._orbit_layout(basis, 25, len(reps), len(xyz), len(k))
    assert (layout is None) == bool(rs.nb.config.DISABLE_JIT)
    assert rs._orbit_layout(basis, 25, len(reps), len(xyz), 2) is None
    mixed = basis + basis[:, ::-1]
    assert rs._orbit_layout(mixed, 25, len(reps), len(xyz), len(k)) is None

    def transmission(p, r):
        return np.exp(-0.011 * p**2 * r)

    fused = rs._propagators(xyz, k, 4, reps, basis, leg_factor=transmission)
    tiled = rs._propagators(
        xyz, k[:2], 4, reps, basis, leg_factor=transmission, tile_rows=3
    )
    full = rs._propagators(
        xyz, k[:2], 4, np.arange(basis.shape[0]), None, leg_factor=transmission
    )
    for direct, old, dense in zip(islice(fused, 2), tiled, full, strict=True):
        np.testing.assert_array_equal(direct, old)
        np.testing.assert_allclose(
            dense @ basis.toarray(), basis @ direct, atol=2e-12, rtol=1e-11
        )


def test_empty_field_and_isolated_site():
    scalar, spin = spherical_phases([1.0, 3.0], np.zeros_like, 2.0, 4)
    assert np.max(np.abs(np.sin(spin))) < 1e-9
    r = k_edge_chi([[1, 2, 0]], [1.0, 3.0], scalar[:, None] + 0.4)
    np.testing.assert_array_equal([r.single, r.full], np.zeros((2, 2)))
    r = k_edge_chi([[0, 0, 0], [1, 2, 3]], [1.0], [[[0.6, 0.4], [0.0, 0.0]]])
    assert r.full[0] == 0


def test_invalid_geometry_and_phases():
    with pytest.raises(ValueError, match="distinct"):
        k_edge_chi(np.zeros((2, 3)), [1.0], np.zeros((1, 2, 2)))
    with pytest.raises(ValueError, match="phases"):
        k_edge_chi([[0.0, 0.0, 0.0]], [1.0], np.zeros((1, 1, 2), complex))
    with pytest.raises(ValueError, match="positive"):
        k_edge_chi([[0.0, 0.0, 0.0]], [0.0], np.zeros((1, 1, 2)))


def test_dirac_phase_slope_from_free_radial_probability():
    # Free-wave Wronskian derivative dδ/dλ for V=λf(r) at λ=0.
    from atomx.constants import C_SQ

    k, radius, step = 2.1, 2.0, 1.0e-4
    energy = k * k / (1 + np.sqrt(1 + k * k / C_SQ))

    def profile(r):
        return (1 - (r / radius) ** 2) ** 2

    def phases(amplitude):
        return spherical_phases([k], lambda x: amplitude * profile(x), radius, 3)[1][0]

    slope = np.sin(phases(step) - phases(-step)) / (2 * step)
    x, w = np.polynomial.legendre.leggauss(60)
    r = (x + 1) * radius / 2
    for l in range(4):
        for branch, small_l in enumerate((l + 1, l - 1) if l else (1,)):
            density = (k * r) ** 2 * (
                spherical_jn(l, k * r) ** 2
                + energy / (energy + 2 * C_SQ) * spherical_jn(small_l, k * r) ** 2
            )
            expected = (
                -(2 + energy / C_SQ) / k * (w @ (profile(r) * density)) * radius / 2
            )
            np.testing.assert_allclose(slope[l, branch], expected, atol=1e-7, rtol=0)
