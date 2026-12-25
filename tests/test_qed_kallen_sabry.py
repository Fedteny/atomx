"""Källén–Sabry two-loop vacuum-polarisation kernel: external-anchored tests.

The KS kernel ``I_KS(x)`` is the exact spectral-density integral of the
proper two-loop VP contribution (Källén & Sabry, Kong. Dans. Vid. Selsk.
Mat.-Fys. Medd. 29, No. 17 (1955)).  These gates mirror the discipline of
``tests/test_qed_uehling.py``: every anchor comes from outside this
package's production path.

Anchors:

* ``I_KS(x)`` vs the Fullerton–Rinker rational fit (PRA 13, 1283 (1976)),
  ported here directly from GRASP92's ``funl.f90`` (the ``L_1`` function,
  which VAC4 uses as ``V_KS = -Z/(πc)² L_1(2cr)/r``; our normalisation is
  ``I_KS = (3/2) L_1``).  FR fitted their coefficients to the exact KS
  function, so this is an external — if approximate — anchor.
* the small-``x`` logarithmic structure ``2.4696105 + 0.2065365 ln x +
  (2/3) ln²x`` extracted analytically from the FR small-``x`` branch.
* the muonic-hydrogen 2S two-loop VP shift vs the published value
  (Pachucki 1996; value confirmed in the KS literature survey) — the
  physics anchor that the kernel prefactor and spectral function are
  jointly correct.  Requires the electron-loop kernel at the muonic
  Bohr scale; see ``test_ks_vs_muhonic_anchor``.
"""

from __future__ import annotations

import numpy as np
import pytest

from atomx.constants import ALPHA
from atomx.corrections import qed as _qed_mod
from atomx.corrections.qed import (
    _ks_I_exact,
    _ks_kernel,
    kallen_sabry_potential,
)

HARTREE_EV = 27.211386245988
HARTREE_MEV = HARTREE_EV * 1.0e3


def _ks_formula_pending() -> bool:
    try:
        _qed_mod._ks_spectral(0.5)
    except NotImplementedError:
        return True
    return False


pytestmark = pytest.mark.skipif(
    _ks_formula_pending(),
    reason="KS spectral formula not transcribed yet — scaffolding only",
)


# ---------------------------------------------------------------------------
# Fullerton–Rinker L_1 (GRASP92 funl.f90, K=1), ported as the external anchor
# ---------------------------------------------------------------------------

_FR_F1 = (1.646407, -2.092942, 9.623100e-01, -2.549600e-01, 1.644040e-01,
          0.0)
_FR_G1 = (1.37691e-01, -4.16667e-01, -9.7486e-02)
_FR_H1 = (4.44444e-01, 1.7361e-02)
_FR_A = 2.2
_FR_B = -1.72


def _funl_l1(x: float) -> float:
    """Fullerton–Rinker ``L_1(x)`` (K=1 branch of GRASP92 FUNL)."""
    if x <= 2.0:
        poly = sum(x**i * c for i, c in enumerate(_FR_F1))
        sg = _FR_G1[0] + x * x * (_FR_G1[1] + x * x * _FR_G1[2])
        sh = _FR_H1[0] + x**4 * _FR_H1[1]
        lx = np.log(x)
        sg = lx * (sg + lx * sh)
        return poly + sg
    s = _FR_A + _FR_B / x
    s = s + (s + _FR_B / x) / x
    return s * np.exp(-x) / x


def _fr_ks_kernel(x: float) -> float:
    """KS kernel in atomx normalisation: I_KS = (3/2) L_1."""
    return 1.5 * _funl_l1(x)


# FR-fit values, computed from the port above at fixed abscissae.
@pytest.mark.parametrize(
    "x, expected",
    [
        (1.0e-2, 1.5625893263e01),
        (1.0e-1, 5.2432120560e00),
        (5.0e-1, 1.5209408259e00),
        (1.0e0, 6.3782850000e-01),
        (1.5e0, 3.1066838608e-01),
        (2.0e0, 1.5986901347e-01),
        (5.0e0, 4.3629554408e-03),
        (1.0e1, 1.5074592678e-05),
    ],
)
def test_kernel_matches_fullerton_rinker_fit(x, expected):
    """Exact spectral kernel vs the FR rational fit (external anchor).

    Tolerance 5e-3 relative: FR fitted coefficients to the exact
    function with stated accuracy ~1e-4, but their small-x branch
    truncates the ln-series, so slack is left at the small-x end.
    """
    assert _ks_kernel(x) == pytest.approx(expected, rel=5e-3)


def test_kernel_matches_defining_quadrature():
    """Spline table vs direct quadrature of the spectral integral."""
    for x in (1.0e-6, 1.0e-3, 0.1, 1.0, 10.0, 40.0):
        assert _ks_kernel(x) == pytest.approx(_ks_I_exact(x), rel=1e-8)


def test_small_x_logarithmic_structure():
    """I_KS(x→0) ≈ 2.4696105 + 0.2065365 ln x + (2/3) ln²x (FR small-x branch).

    Coefficients extracted from the FR rational branch at x→0
    (L₁ → 1.646407 + 0.137691 ln x + 0.444444 ln²x, times 3/2).
    Checked at x = 1e-8 where the ln² term dominates.
    """
    x = 1.0e-8
    lx = np.log(x)
    expected = 2.4696105 + 0.2065365 * lx + (2.0 / 3.0) * lx * lx
    assert _ks_kernel(x) == pytest.approx(expected, rel=1e-3)


def test_potential_prefactor_and_sign():
    """V_KS(r) = -(2Zα/3π)(α/π) I_KS(2cr)/r: attractive, α/π-scaled."""
    r = 0.01
    Z = 28
    v = kallen_sabry_potential(r, Z)
    assert v < 0.0  # attractive, same sign as Uehling
    x = 2.0 * r / ALPHA
    expected = (-2.0 * Z * ALPHA / (3.0 * np.pi) * (ALPHA / np.pi)
                * _ks_kernel(x) / r)
    assert v == pytest.approx(expected, rel=1e-12)
    # Magnitude ordering: |V_KS| ~ (α/π)·|V_Uehling| for the same r
    # when the kernels are of comparable size (they differ only by
    # O(1) two-loop spectral corrections).
    from atomx.corrections.qed import uehling_potential
    ratio = abs(v / uehling_potential(r, Z)) / (ALPHA / np.pi)
    assert 0.1 < ratio < 10.0


def test_ks_vs_muhonic_hydrogen_anchor():
    """Physics anchor: two-loop VP shift of the muonic-hydrogen 2S state.

    Published value (Pachucki, Phys. Rev. A 53, 2092 (1996);
    Karshenboim–Ivanov–Shabaev, Can. J. Phys. 76, 503 (1998)):
    ΔE_KS(μH 2S) ≈ 1.8949 meV.  The muon orbits at the muonic Bohr
    scale a_μ = a_0 (m_e/m_μ); the polarized loop is e⁺e⁻, so the
    kernel argument is x = 2 m_e c r with r on the muonic scale.

    Evaluated here with the nonrelativistic μH 2S density
    |ψ(r)|² = (1/(8π a_μ³)) e^{-r/a_μ} · (2 - r/a_μ)²  (2S hydrogenic).
    """
    from scipy.integrate import quad

    m_mu_over_me = 206.7682830
    a_mu = 1.0 / m_mu_over_me  # a_0 = 1 in atomic units
    Z = 1

    def density(r):
        rho = r / a_mu
        return (1.0 / (8.0 * np.pi * a_mu**3)) * np.exp(-rho) * (2.0 - rho)**2

    def integrand(r):
        return 4.0 * np.pi * r * r * density(r) * kallen_sabry_potential(r, Z)

    energy_hartree, _ = quad(integrand, 0.0, np.inf, epsrel=1e-10, limit=200)
    energy_mev = energy_hartree * HARTREE_MEV
    # Literature: ΔE_KS(μH 2S) = 1.8949 meV (Pachucki 1996).
    assert energy_mev == pytest.approx(1.8949, rel=5e-3)
