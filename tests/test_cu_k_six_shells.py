"""Copper M3 cross-checks against independent layers and direct Fourier sums."""

import json
from collections import Counter
from itertools import product

import numpy as np
import pytest
from scipy.constants import Boltzmann, atomic_mass, hbar

from scripts import cu_k_lattice as lat
from scripts import cu_k_six_shells as six


def test_independent_296k_neutron_checks():
    v, k = map(np.asarray, zip(*six.bonds(), strict=True))
    assert Counter((v**2).sum(1)) == {2: 12, 4: 6, 6: 24, 8: 12, 10: 24, 12: 8}
    # Paper Table VII, first axial constraint. Signed mirror on the fifth shell.
    mat = dict(zip(map(tuple, v), k, strict=True))
    np.testing.assert_allclose(
        [mat[r][0, 1] for r in [(1, 1, 0), (2, 2, 0), (3, 1, 0), (-3, 1, 0)]],
        [14.820, 0.396, -0.055, 0.055],
    )
    assert len(six.interplanar()) == 7
    # Long-wave limits in GPa using the measured lattice constant (Table III).
    c = (v[:, 0] ** 2 @ k[:, 0, 0]) / (2 * 3.6147e-10) * 1e-9
    assert c == pytest.approx(169.31972, abs=1e-4)
    shear = (v[:, 0] ** 2 @ k[:, 1, 1]) / (2 * 3.6147e-10) * 1e-9
    assert shear == pytest.approx(75.26489, abs=1e-4)


def test_direct_cubic_grid_against_primitive_fft():
    # Uniform primitive q points up to reciprocal translations, Cartesian
    # Hessian summed directly. n=3 aliases the far shells intentionally.
    n = 3
    x = np.array([[1, 1, 0], [3, -1, 0], [2, 1, -1]])
    k = np.array(list(product(range(n), repeat=3)))[1:]
    q = k @ (np.ones((3, 3)) / 2 - np.eye(3)) * (2 * np.pi / n)
    m = 63.546 * atomic_mass
    dyn = sum((1 - np.cos(q @ v))[:, None, None] * b for v, b in six.bonds())
    w, e = np.linalg.eigh(dyn / m)
    w = np.sqrt(w)
    weight = (1 + 2 / np.expm1(hbar * w / (Boltzmann * 293))) / w
    tensor = np.einsum("qr,qis,qjs,qs->rij", 1 - np.cos(q @ x.T), e, e, weight)
    tensor *= hbar * 1e20 / (n**3 * m)
    (actual,), freq = six.covariance(n, x, temps=(293,))
    np.testing.assert_allclose(actual, tensor, rtol=1e-8, atol=1e-12)
    assert freq[0] == pytest.approx(w.min() / (2 * np.pi * 1e12), rel=1e-8)


def test_negative_stiffness_rejected():
    def unstable():
        for v, b in six.bonds():
            yield v, -b

    with pytest.raises(ArithmeticError, match="unstable"):
        lat.covariance(4, np.array([1, 1, 0]), bonds_fn=unstable)


def test_matched_window():
    folder = lat.ENDPOINT.parent.parent / "six_shells"
    report = json.loads((folder / "report.json").read_text())
    for name, digest in report["outputs"].items():
        assert lat.cu.foil.sha256(folder / name) == digest
    data = np.loadtxt(folder / "prediction.csv", skiprows=1, delimiter=",")
    prev = np.loadtxt(
        lat.ENDPOINT.parent / "ten/prediction.csv", skiprows=1, delimiter=","
    )
    assert data.shape == (610, 12)
    np.testing.assert_array_equal(data[:, :3], prev[:, :3])
    np.testing.assert_allclose(data[:, 2] + data[:, 5], data[:, 3], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        data[:, 2] + data[:, 5:11].sum(1), data[:, 4], rtol=0, atol=1e-12
    )
    assert report["checks"]["mesh_chi"] < 0.0005
    assert report["checks"]["pair_mesh_max_A2"] < 1e-5
    assert report["checks"]["angular_integral"] < 1e-8
    assert report["growth_milli_A2"]["closer_110"]
    assert not report["criteria"]["cooling"]["R"]
    assert not report["criteria"]["cooling"]["high_R"]
    assert report["passed"] == all(all(v.values()) for v in report["criteria"].values())
