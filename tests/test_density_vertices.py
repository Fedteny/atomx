"""Signed finite-q matrix elements on independent plane-wave bases."""

import numpy as np
import pytest

from atomx.embedding.band_bse import g_sphere, static_chi0, transition_density
from atomx.embedding.density_vertices import q_partners, transition_density_q


@pytest.mark.parametrize("direction", [1, -1])
def test_folded_transfer_against_bloch_integral(direction):
    # Unordered shifted mesh with representatives on both sides of zero.
    mesh = np.array([3, 2, 1])
    cells = np.array([[2, 0, 0], [1, 1, 0], [0, 0, 0], [2, 1, 0], [0, 1, 0], [1, 0, 0]])
    points = (cells / mesh + 0.125 + 0.5) % 1 - 0.5
    q = direction * np.array([1 / 3, 1 / 2, 0])
    p, u = q_partners(points, mesh, q)
    forward = [4, 0, 1, 2, 5, 3]
    np.testing.assert_array_equal(p, forward if direction == 1 else np.argsort(forward))
    np.testing.assert_allclose(points[p], points + q - u, rtol=0, atol=1e-14)
    i = 5 if direction == 1 else 3
    np.testing.assert_array_equal(u[i], [direction, direction, 0])

    g = np.array([[0, 0, 0], [-1, -1, 0], [0, 0, 1]])
    h = np.array([[1, 1, 0], [0, 0, 0], [0, 0, -1], [-1, -1, 0]])
    a = np.array([[1, 1j, 0], [1, -1j, 2]]) / np.sqrt([[2], [6]])
    b = np.array([[1j, 1, -1j, -1]]) / 2
    fields = np.array([[0, 0, 0], [1, 1, 0], [-1, -1, 0], [0, 0, -1]])
    rho = transition_density_q(b, a, h, g, fields, wrap=u[i])
    assert rho.shape == (1, 2, 4)

    # Direct cell average; each residual integer harmonic has |n| < 7.
    x = np.indices((7, 7, 7)).reshape(3, -1).T / 7
    psi = np.exp(2j * np.pi * x @ (g + points[i]).T) @ a.T
    phi = np.exp(2j * np.pi * x @ (h + points[p[i]]).T) @ b.T
    for j, field in enumerate(fields):
        wave = np.exp(2j * np.pi * x @ (q + field))
        exact = phi.conj().T @ (psi * wave[:, None]) / len(x)
        np.testing.assert_allclose(rho[:, :, j], exact, rtol=0, atol=1e-12)
    reverse = transition_density_q(a, b, g, h, -fields, wrap=-u[i])
    np.testing.assert_allclose(reverse, rho.conj().swapaxes(0, 1), rtol=0, atol=1e-12)


def test_zero_q_matches_common_grid_fft():
    g = np.array([[0, 0, 0], [1, -1, 0], [-1, 1, 1]])
    bands = np.array([[1, 1j, 0], [1, -1j, 2]]) / np.sqrt([[2], [6]])
    fields = g[[2, 0, 1, 2]]  # Repeated requests preserve their order.
    fft = transition_density(bands, bands, g, [8, 8, 8], 317.0, fields)
    rho = transition_density_q(bands, bands, g, g, fields, wrap=[0, 0, 0])
    np.testing.assert_allclose(rho, fft, rtol=0, atol=1e-12)


def test_sparse_basis_has_zero_extension_not_fft_aliases():
    g = [[0, 0, 0]]
    far = [2**32, -(2**32), 2**32]
    rho = transition_density_q([[1j]], [[1]], [far], g, [*g, far], wrap=[0, 0, 0])
    np.testing.assert_array_equal(rho, [[[0, -1j]]])


def test_empty_sphere_preserves_band_axes_and_basis_checks():
    empty, _ = g_sphere(np.eye(3), np.array([0.25, 0, 0]), 0.125)
    g = [[0, 0, 0], [1, 0, 0]]
    for fields in (empty, np.empty(0, dtype=np.int64), empty.reshape(0, 3), []):
        rho = transition_density_q(np.eye(2), [[1]], g, g[:1], fields, wrap=[0, 0, 0])
        assert rho.shape == (2, 1, 0) and np.iscomplexobj(rho)
        with pytest.raises(ValueError, match="duplicate"):
            transition_density_q(np.eye(2), [[1]], g[:1] * 2, g[:1], fields, wrap=[0, 0, 0])


def test_static_chi0_keeps_relative_phase_and_applies_spin_volume_once():
    b = np.array([[1, 1j]]) / np.sqrt(2)
    rho = transition_density_q(b, [[1]], [[1, 0, 0], [1, 1, 0]], [[0, 0, 0]],
                               [[0, 0, 0], [0, 1, 0]], wrap=[1, 0, 0])
    chi = static_chi0(rho.reshape(1, 2), np.array([-2.0]), vol=8.0, spin=2)
    expected = -np.array([[1, -1j], [1j, 1]]) / 16
    np.testing.assert_allclose(chi, expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize(("k2", "mesh", "qx"), [
    (0.5, (3, 1, 1), 0.0),  # incomplete
    (1.0, (2, 1, 1), 0.5),  # duplicate modulo reciprocal lattice
    (0.3, (2, 1, 1), 0.5),  # nonuniform
    (0.5, (2, 1, 1), 0.1),  # incompatible transfer
    (0.5, (2.0, 1, 1), 0.5),
    (np.nan, (2, 1, 1), 0.5),
    (0.5, (2, 1, 1), np.inf),
    (0.5, (2, 1, 1), 2**63),
    (0.5, (2**62, 4, 1), 0.5),
])
def test_invalid_mesh_or_transfer(k2, mesh, qx):
    with pytest.raises(ValueError):
        q_partners([[0, 0, 0], [k2, 0, 0]], mesh, [qx, 0, 0])


def test_wrap_must_be_integral_even_if_each_mesh_step_rounds():
    points = [[0, 0, 0], [0.5, 8e-9, 0]]
    with pytest.raises(ValueError, match="wrap"):
        q_partners(points, [2, 1, 1], [0.5, -8e-9, 0])


@pytest.mark.parametrize(("name", "value"), [
    ("g_k", [[0, 0, 0], [0, 0, 0]]),
    ("g_kq", [[0, 0, 0], [0, 0, 0]]),
    ("c_k", [[1], [0]]),
    ("c_kq", [[np.nan, 0]]),
    ("g_kq", [[0, 0], [1, 0]]),
    ("g_list", [[0, 0, 0.5]]),
    ("wrap", [0.1, 0, 0]),
    ("wrap", [0, 0]),
    ("wrap", np.array([2**64 - 1, 0, 0], dtype=np.uint64)),
    ("g_list", [[2**63 - 1, 0, 0]]),
])
def test_invalid_vertices(name, value):
    g, c = [[0, 0, 0], [1, 0, 0]], [[1, 0]]
    args = dict(c_kq=c, c_k=c, g_kq=g, g_k=g, g_list=g, wrap=[1, 0, 0])
    args[name] = value
    with pytest.raises(ValueError):
        transition_density_q(**args)
