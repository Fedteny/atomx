"""Independent finite-crystal and path checks for the Cu phonon diagnostic."""

import json
from itertools import product

import numpy as np
import pytest
from scipy.constants import Boltzmann, atomic_mass, hbar

from scripts import cu_k_lattice as lat


def test_direct_finite_crystal_modes():
    # Direct real-space Hessian of a 4³ primitive periodic crystal.
    # Construct bond stiffnesses using local bond-frame eigenvalues,
    # independently of the Cartesian matrix construction in the driver.
    n = 4
    positions = np.array(list(product(range(n), repeat=3)))
    basis = np.ones((3, 3), int) - np.eye(3, dtype=int)
    x = positions @ basis
    ix = {tuple(v): i for i, v in enumerate(positions)}
    spring = np.zeros((n**3, 3, n**3, 3))
    for offset in product(range(-2, 3), repeat=3):
        r = np.array(offset)
        if r @ r not in (2, 4):
            continue
        if r @ r == 2:
            u = r / np.sqrt(2)
            v = (r == 0).astype(float)
            w = np.cross(u, v)
            coupling = 27.907 * np.outer(u, u) - 1.351 * (
                np.outer(v, v) + np.outer(w, w)
            )
        else:
            coupling = -0.198 * np.eye(3) + 0.157 * np.outer(r / 2, r / 2)
        step = np.rint(np.linalg.solve(basis, r)).astype(int)
        for i, p in enumerate(positions):
            j = ix[tuple((p + step) % n)]
            spring[i, :, j, :] -= coupling
            spring[i, :, i, :] += coupling
    vals, vecs = np.linalg.eigh(spring.reshape(3 * n**3, -1))
    assert np.max(abs(vals[:3])) < 1e-11 and vals[3] > 0
    mass = 63.546 * atomic_mass
    omega = np.sqrt(vals[3:] / mass)
    delta = vecs[:, 3:].reshape(n**3, 3, -1) - vecs[None, :3, 3:]
    tensor, f = lat.covariance(n, x, temps=(0, 293))
    assert f[1] == pytest.approx(omega.max() / 2 / np.pi / 1e12, rel=1e-8)
    for j, t in enumerate((0, 293)):
        strength = hbar * 1e20 / (2 * mass * omega)
        if t:
            strength *= 1 + 2 / np.expm1(hbar * omega / (Boltzmann * t))
        expected = (delta * strength) @ delta.swapaxes(1, 2)
        np.testing.assert_allclose(tensor[j], expected, rtol=1e-8, atol=1e-12)


def test_distinct_equal_radius_orbits_and_rotations():
    sep = np.array([[3, 3, 0], [4, 1, 1], [1, 1, 0], [1, -1, 0]])
    (d,), _ = lat.covariance(20, sep, temps=(293,))
    assert not np.isclose(sep[0] @ d[0] @ sep[0], sep[1] @ d[1] @ sep[1])
    mirror = np.diag([1, -1, 1])
    np.testing.assert_allclose(mirror @ d[2] @ mirror, d[3], rtol=0, atol=1e-13)
    xyz, _ = lat.cu.shells.sites(8)
    catalog = list(lat.orbits(np.rint(xyz / lat.HALF).astype(int)))
    assert [len(v) for v, _ in catalog] == [10, 147, 977, 2405, 910]
    assert [m.sum() for _, m in catalog] == lat.cu.COUNT


def test_revisit_and_conditioning():
    x = np.array([[0, 0, 0], [1, 1, 0], [2, 2, 0], [1, 1, 0]])
    (d,), _ = lat.covariance(20, x[:, None] - x[None], temps=(293,))
    expected = lat.axes()[0] @ d[0, 2] @ lat.axes()[0]
    np.testing.assert_allclose(lat.variance(x[None], d[None]), expected, rtol=1e-12)
    v, parallel = lat.condition(d[0, 1], d[0, 2])
    assert parallel == pytest.approx(expected)
    cross = (d[0, 1] + d[0, 2] - d[1, 2]) / 2
    cov = d[0, 1] - cross @ np.linalg.solve(d[0, 2], cross.T)
    np.testing.assert_allclose(v, np.diag(lat.axes() @ cov @ lat.axes().T)[1:])
    assert not np.isclose(v[0], v[1])
    _, args = lat.cu.inputs(lat.cu.TF_COMPACT)
    source = tuple(z[::30] for z in args)
    iso = lat.debye.correlated_debye_msrd([lat.bend.R, 2 * lat.bend.R])
    np.testing.assert_allclose(
        lat.bending(iso[:, None, None] * np.eye(3), source, 16),
        lat.bend.correction(293, *source),
        atol=1e-12,
        rtol=0,
    )


@pytest.mark.parametrize(
    "n,v,t",
    [(2, [1, 1, 0], 0), (81, [1, 1, 0], 0), (8, [1, 0, 0], 0), (4, [1, 1, 0], -1)],
)
def test_reject_bad_inputs(n, v, t):
    with pytest.raises(ValueError):
        lat.covariance(n, np.array(v), temps=(t,))


def test_archives_and_additive_signs():
    folder = lat.ENDPOINT.parent / "ten"
    info = json.loads((folder / "report.json").read_text())
    assert info["outputs"]["prediction.csv"] == lat.cu.foil.sha256(
        folder / "prediction.csv"
    )
    data = np.loadtxt(folder / "prediction.csv", skiprows=1, delimiter=",").reshape(
        10, 61, 12
    )
    np.testing.assert_allclose(
        data[[0, -1], :, :11], lat.endpoints(), atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(data[:, :, 2] + data[:, :, 5], data[:, :, 3], atol=1e-12)
    np.testing.assert_allclose(
        data[:, :, 2] + data[:, :, 5:11].sum(-1), data[:, :, 4], atol=1e-12
    )
    assert info["checks"]["single_leg"] < 1e-9
    assert not info["passed"]
    assert not info["criteria"]["cooling"]["high_R"]
