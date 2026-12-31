"""Free Dirac open-boundary response to analytic two-component sources.

Fixed R=8 bohr, s/p/d waves, energies 0.55 and 3.75 Ha. Gaussian tails
are smaller than exp(-64) times a radial polynomial. Test independent
delta-energy normalization and the sign of P-Q interference at 2e-7
relative or 2e-9 absolute. The real part after sea subtraction should
also reproduce the positive-energy principal value at this accuracy.
"""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.interpolate import BSpline

from atomx.constants import C_SQ, C
from atomx.numerics.bspline.basis import prepare_bspline_data
from atomx.numerics.bspline.dirac_assembly import build_dirac_matrices
from atomx.properties.transitions.open_poles import projected_block


def _gaussian_dual(ws, kappa):
    """Integrate <B_i|f> independent of the interior matrix quadrature."""
    order, weights = np.polynomial.legendre.leggauss(18)
    edges = np.unique(ws["t"])
    step = np.diff(edges)[:, None] / 2
    r = (edges[:-1, None] + step * (1 + order)).ravel()
    w = (weights * step).ravel()
    n = ws["ns"]
    out = np.zeros((2 * n, 2))
    ell = kappa if kappa > 0 else -kappa - 1
    for i, l in enumerate((ell, ell - np.sign(kappa))):
        knots, degree = (ws["tp"], ws["ksp"] - 1) if not i else (ws["t"], ws["ksq"] - 1)
        b = BSpline.design_matrix(r, knots, degree)
        # Multiply the source small component by c to make relative phase
        # errors visible even at low kinetic energies.
        v = b.T @ (w * r ** (l + 1) * np.exp(-r * r))
        out[i * n : i * n + len(v), i] = v * (C if i else 1.0)
    return out


def _density(energy, kappa, sign):
    """Analytic free density for f=(r^(l+1), ±c r^(l'+1)) exp(-r²).

    The delta-E normalized large component is A p r j_l(pr).
    Integral r^(l+2) exp(-r²) j_l(pr) dr on [0,infinity) is
    sqrt(pi) p^l exp(-p²/4) / 2^(l+2). The lower component
    carries sign(kappa) from the free radial Dirac equation.
    """
    if energy == 0:
        return 0.0
    p = np.sqrt(energy * (2 + energy / C_SQ))
    norm = np.sqrt((2 + energy / C_SQ) / (np.pi * p))
    rel = np.sign(kappa) * np.sqrt(energy / (energy + 2 * C_SQ))
    ell = kappa if kappa > 0 else -kappa - 1
    a = norm * p * np.sqrt(np.pi) * np.exp(-p * p / 4) / 4
    return (
        a * ((p / 2) ** ell + sign * C * rel * (p / 2) ** (ell - np.sign(kappa)))
    ) ** 2


@pytest.mark.parametrize("kappa", [-1, 1, -2, 2])
def test_open_free_dirac_gaussian(kappa):
    k = 9
    t = np.r_[np.zeros(k), np.linspace(0.0, 8.0, 81)[1:], np.full(k - 1, 8.0)]
    ws = prepare_bspline_data(t, len(t) - k, k, n_gauss=14, kinetic_balance=True)
    n = ws["ns"]
    h, s = build_dirac_matrices(n, kappa, 0, ws)
    block = projected_block(ws, h, s, kappa, np.empty((2 * n, 0)))
    sources = _gaussian_dual(ws, kappa) @ np.array([[1.0, 1.0], [1.0, -1.0]])
    for energy in (0.55, 3.75):
        response = []
        for col, sign in enumerate((1, -1)):
            real, width, _ = block.evaluate(energy, sources[:, col : col + 1])
            # At 200 Ha the omitted density decays faster than E^4 exp(-E).
            pv, err = quad(
                _density,
                0,
                200,
                args=(kappa, sign),
                weight="cauchy",
                wvar=energy,
                epsabs=1e-11,
                epsrel=1e-11,
            )
            assert err < 1e-9
            assert width == pytest.approx(
                2 * np.pi * _density(energy, kappa, sign), rel=2e-7, abs=2e-9
            )
            assert real == pytest.approx(pv, rel=2e-7, abs=2e-9)
            response.append([real, width])
        assert abs(response[0][1] - response[1][1]) > 1e-3
        np.testing.assert_allclose(
            block.evaluate(energy, sources)[:2],
            np.sum(response, axis=0),
            rtol=1e-10,
            atol=1e-11,
        )
