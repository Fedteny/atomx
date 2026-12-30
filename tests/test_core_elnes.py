"""Independent Fourier and occupation controls for the Cu calculation."""

import numpy as np
import pytest

from atomx.embedding.band_optics import signed_g
from atomx.embedding.core_elnes import CoreP
from scripts.exciting_core_scf import cu_mesh, update


def test_gaussian_projected_plane_wave():
    # Real-space Gaussian core N x_i exp(-a r²), exact Cartesian transforms.
    a = 1.3
    r = np.arange(0.002, 9, 0.004)
    core = CoreP(r, np.full_like(r, 0.004), r**2 * np.exp(-a * r * r), 12)
    k = np.array([[0.0, 0.0, 0.0], [0.29, 1.32, -0.77], [-1.06, -0.71, 2.33]])
    c = np.array([[0.1j, 1, 2 - 0.3j], [-0.3, 0.2j, 0.75]])
    vol = 17.0
    const = (
        2
        * np.sqrt(a)
        * (2 * a / np.pi) ** 0.75
        * (np.pi / a) ** 1.5
        / (2 * a * np.sqrt(vol))
    )

    def f(g):
        return const * np.exp(-(g * g).sum(axis=1) / (4 * a))

    def overlap(g):
        return 1j * g * f(g)[:, None]

    d = f(k)[:, None, None] * (np.eye(3) - k[:, :, None] * k[:, None, :] / (2 * a))
    np.testing.assert_allclose(
        core.dipole(c, k, vol), np.einsum("bg,gij->bij", c, d), atol=2e-9, rtol=0
    )
    for q in (np.zeros(3), np.array([-0.3, 0.24, 0.58]), np.array([1.0, 6.0, 3.0])):
        form = np.exp(-(q @ q) / (8 * a)) * (np.eye(3) - np.outer(q, q) / (4 * a))
        expected = c @ (overlap(k - q) - overlap(k) @ form)
        np.testing.assert_allclose(
            core.vertex(c, k, vol, q), expected, rtol=0, atol=1e-11
        )
    with pytest.raises(ValueError, match="outside"):
        core.vertex(c, k, vol, [50, 0, 0])


def test_unfolded_mesh_and_constrained_hole():
    assert cu_mesh().shape == (256, 3)
    energy = np.array([[-100, -50, -50, -50, -1, 2], [-100, -50, -50, -50, 1, 3.0]])
    k = np.array([0.25, 0.75])
    f, mu = update(energy, k, 0.2, 1 / 32, 9 - 1 / 32)
    assert k @ f.sum(axis=1) == pytest.approx(9 - 1 / 32)
    assert k @ f[:, 1:4].sum(axis=1) == pytest.approx(6 - 1 / 32)
    assert f[0, 4] > f[1, 4] and 0 < mu < 1
    energy[0, 4] = -55
    with pytest.raises(ValueError, match="isolated"):
        update(energy, k, 0.2, 1 / 32, 9 - 1 / 32)


def test_odd_fft_positive_boundary():
    modes, _ = signed_g(np.array([[13, 14, 12]]), [27, 27, 24], np.eye(3), 1)
    np.testing.assert_array_equal(modes, [[13, -13, -12]])


def test_partial_waves_match_cartesian_plane_waves():
    """Independent PW expansion in complex Y_lm including negative m."""
    from scipy.integrate import simpson
    from scipy.special import sph_harm_y, spherical_jn

    from atomx.embedding.core_elnes import partial_wave_vertices

    r = np.linspace(0.00001, 5, 251)
    p = r**2 * np.exp(-3 * r**2)
    pw = CoreP(r, simpson(np.eye(len(r)), x=r), p, 10)
    k = np.array([[0.13, -0.22, 0.29], [0.17, 0.43, -0.25]])
    norm = np.linalg.norm(k, axis=1)
    angles = np.arccos(k[:, 2] / norm), np.arctan2(k[:, 1], k[:, 0])
    lm = [(l, m) for l in range(9) for m in range(-l, l + 1)]
    waves = np.stack(
        [
            4
            * np.pi
            * 1j**l
            * sph_harm_y(l, m, *angles).conj()[:, None]
            * spherical_jn(l, norm[:, None] * r)
            for l, m in lm
        ],
        axis=2,
    )
    axes = np.array([[2.0, -2.0, 1.0], [-1.0, 2.0, 2.0]]) / 3
    q = np.array([0.0, 0.001, 0.7, 5.0])
    op = partial_wave_vertices(r, p, 8, axes, q)
    got = np.einsum("qaijm,bjm->qabi", op, waves, optimize=True)
    for a, axis in enumerate(axes):
        np.testing.assert_allclose(
            got[0, a], pw.dipole(np.eye(2), k, 1) @ axis, rtol=0, atol=1e-9
        )
        for j, t in enumerate(q[1:], 1):
            np.testing.assert_allclose(
                got[j, a], pw.vertex(np.eye(2), k, 1, t * axis), rtol=0, atol=1e-9
            )
