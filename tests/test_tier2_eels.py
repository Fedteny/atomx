"""Independent checks of incoherent aperture integration and powder reduction."""

import numpy as np
import pytest
from scipy.integrate import lebedev_rule

from atomx.constants import ALPHA_SQ, HARTREE_EV
from atomx.embedding.core_elnes import partial_wave_vertices
from atomx.embedding.elnes_aperture import (
    convergent_sticks,
    measured_low_loss,
    powder_strength,
)
from atomx.embedding.elnes_transport import annular_sticks


@pytest.mark.parametrize("a,b", [(0.2, 2.55), (3, 3), (18, 4), (100, 250)])
def test_constant_cross_section(a, b):
    q = np.array([0.00001, 1.0, 10.0, 100.0])
    loss = np.array([100.0, 950.0, 2000.0])
    s = q[:, None] ** 4 * np.ones_like(loss)
    result = convergent_sticks(
        loss, q, s, beam_eV=1e5, convergence_mrad=a, collection_mrad=b, order=128
    )

    def k(energy):
        t = energy / HARTREE_EV
        return np.sqrt(t * (2 + ALPHA_SQ * t))

    expected = k(1e5 - loss) / k(1e5) * 4 * np.pi * np.sin(b / 2000) ** 2
    np.testing.assert_allclose(result, expected, rtol=2e-6, atol=0)


def test_caps_reciprocity_and_parallel_limit():
    loss = [930.0, 965.0]
    q = np.array([0.001, 0.25, 1.0, 2.0])
    s = q[:, None] ** 2 * np.array([[1.0, 4.0], [3.0, 1.0], [1.5, 1.0], [0.5, 0.7]])

    def f(a, b):
        return convergent_sticks(
            loss, q, s, beam_eV=1e5, convergence_mrad=a, collection_mrad=b
        )

    np.testing.assert_allclose(
        f(5, 3) * np.sin(0.0025) ** 2, f(3, 5) * np.sin(0.0015) ** 2, rtol=1e-12, atol=0
    )
    np.testing.assert_array_equal(
        f(0, 3), annular_sticks(loss, q, s, beam_eV=1e5, inner_mrad=0, outer_mrad=3)
    )
    with pytest.raises(ValueError, match="outside"):
        f(20, 20)
    with pytest.raises(ValueError, match="semi-angle"):
        f(-2, 3)


def test_rotation_trace_against_explicit_directions():
    r = np.linspace(0.001, 1.9, 15)
    p = r * r * np.exp(-4 * r)
    q = [0, 0.35, 2.0]
    rng = np.random.default_rng(142)
    wave = rng.normal(size=(4, len(r), 81)) + 1j * rng.normal(size=(4, len(r), 81))
    v = partial_wave_vertices(r, p, 8, [[0, 0, 1]], q)
    actual = powder_strength(v, wave)
    xyz, w = lebedev_rule(19)
    # The projected amplitude has degree <=9 in the direction, intensity <=18.
    ref = np.zeros_like(actual)
    for i in range(0, len(w), 12):
        sl = slice(i, i + 12)
        d = partial_wave_vertices(r, p, 8, xyz.T[sl], q)
        amp = np.einsum("qaprm,brm->qapb", d, wave, optimize=True)
        ref += np.einsum("qapb,a->qb", abs(amp) ** 2, w[sl]) / (4 * np.pi)
    np.testing.assert_allclose(actual, ref, rtol=1e-10, atol=0)
    with pytest.raises(ValueError, match="incomplete"):
        powder_strength(v[..., :-1], wave[..., :-1])


def test_measured_low_loss_retains_signed_shifts_and_tails():
    z, lo, hi = measured_low_loss([1, 0, 4], [1, 2, 1], zero_index=1)
    np.testing.assert_array_equal(z, [0.5, 1.25, 2])
    assert (lo, hi) == (0.25, 1)
    for p, i in (([-1, 2], 0), ([0, 0], 1), ([2, 3], 2)):
        with pytest.raises(ValueError):
            measured_low_loss([1, 2], p, zero_index=i)


def test_long_wave_powder_matches_trace():
    from scripts.tier2_compare import directional_response

    x, w = np.polynomial.legendre.leggauss(4)
    d = np.array([[1.0, 0.0, 0.4], [1.0, 0.0, 0.4], [0.0, 3.0, 0.1]])
    data = directional_response(d, np.rad2deg(np.arccos(x)))
    np.testing.assert_allclose((w / 2) @ data, d.mean(0), rtol=1e-14)
    np.testing.assert_allclose(directional_response(d, [0, 90]), d[[2, 0]], atol=1e-14)
