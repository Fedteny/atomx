"""Independent radial and angular anchors for a spin-averaged frozen shell."""

import numpy as np
import pytest

from atomx.constants import HARTREE_EV
from atomx.scattering.r_matrix import ExchangeShell, compute_single_channel
from atomx.scattering.r_matrix.internal_region import (
    _fock_matrix,
    _gauss_legendre_per_cell,
)


def test_exchange_matrix_analytic_polynomials():
    # P=√3 r, trial pair (r,r²) on [0,1]. Integrate each ordered triangle.
    r, w = _gauss_legendre_per_cell(np.linspace(0, 1, 201), 16)
    b = np.column_stack([r, r**2])
    shell = ExchangeShell("1s", 0, 2, lambda x: np.sqrt(3) * x)
    p = np.array([2, 3])
    expected = -3 * (1 / (p[:, None] + 1) + 1 / (p + 1)) / (p[:, None] + p + 1)
    np.testing.assert_allclose(
        _fock_matrix(r, w, b, 0, [shell]), expected, atol=1.0e-7, rtol=0
    )


def test_p_shell_exact_discrete_integral_and_sign():
    # For a filled p shell acting on p, the scalar and quadrupole
    # coefficients are 1 and 2/5. Compare to a dense two-radius quadrature.
    r, w = _gauss_legendre_per_cell(np.linspace(0, 1, 8), 8)
    b = np.column_stack([r, r**2 * (1 - 2 * r)])
    shell = ExchangeShell("2p", 1, 6, lambda x: np.sqrt(5) * x**2)
    high = np.maximum.outer(r, r)
    kernel = (1 + 0.4 * (np.minimum.outer(r, r) / high) ** 2) / high
    f = b * (w * shell.radial(r))[:, None]
    matrix = _fock_matrix(r, w, b, 1, [shell])
    np.testing.assert_allclose(matrix, -f.T @ kernel @ f, atol=1.0e-14, rtol=0)
    assert matrix[0, 1] > 0
    assert np.linalg.eigvalsh(matrix).max() < 0


def test_exchange_phase_slope():
    # First derivative with respect to 1s population, as a free-wave Born integral.
    k = 1.2

    def shift(occ):
        res = compute_single_channel(
            np.zeros_like,
            [k * k * HARTREE_EV / 2],
            a_au=1,
            n_basis=70,
            n_gauss=16,
            exchange_shells=(ExchangeShell("1s", 0, occ, lambda x: np.sqrt(3) * x),),
        )
        assert res.provenance["exchange_shells"] == [("1s", 0, occ)]
        return res.phase_shift_rad[0]

    x, w = np.polynomial.legendre.leggauss(60)
    r = (x + 1) / 2
    # ∫_0^r s sin(ks) ds, twice for the two triangles.
    inside = np.sin(k * r) / k**2 - r * np.cos(k * r) / k
    expected = 3 / k * (w @ (np.sin(k * r) * inside))
    h = 2.0e-4
    np.testing.assert_allclose(
        (4 * shift(h) - shift(2 * h)) / (2 * h), expected, atol=1.0e-6, rtol=0
    )


def test_invalid_or_duplicate_shell_rejected():
    with pytest.raises(ValueError, match="occupied"):
        ExchangeShell("1s", 0, 3, np.ones_like)
    shell = ExchangeShell("1s", 0, 2, np.ones_like)
    with pytest.raises(ValueError, match="duplicate"):
        compute_single_channel(np.zeros_like, [1.0], exchange_shells=(shell, shell))
    with pytest.raises(ValueError, match="real radial"):
        compute_single_channel(
            np.zeros_like,
            [1.0],
            exchange_shells=(ExchangeShell("s", 0, 1, lambda x: x * 1j),),
        )
