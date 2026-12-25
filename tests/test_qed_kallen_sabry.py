"""Källén–Sabry two-loop vacuum-polarisation kernel: external-anchored tests.

The KS kernel ``I_KS(x)`` is the exact spectral-density integral of the
two-loop VP contribution (reducible + irreducible, electron loop),
transcribed from Karshenboim–Ivanov–Korzinin, arXiv:1311.5784,
Eqs. (9)–(10).  These gates mirror the discipline of
``tests/test_qed_uehling.py``: every anchor comes from outside this
package's production path.

Anchors:

* ``I_KS(x)`` vs the Fullerton–Rinker rational fit (PRA 13, 1283 (1976)),
  ported here directly from GRASP92's ``funl.f90`` (the ``L_1`` function,
  which VAC4 uses as ``V_KS = -Z/(πc)² L_1(2cr)/r``; our normalisation is
  ``I_KS = (3/2) L_1``).  FR fitted their coefficients to the exact KS
  function, so this is an external — if approximate — anchor.  The fit is
  trustworthy for ``1e-2 ≲ x ≲ 2``; at ``x = 5, 10`` it underestimates
  by 5.7 % / 22.6 % and the anchors there are exact-quadrature values
  instead.
* the small-``x`` behaviour of the *exact* kernel: it is finite at
  ``x = 0`` with ``I_KS(0) = ∫_0^1 F_KS(v) dv ≈ 93.0719``.  The
  ``2.4696105 + 0.2065365 ln x + (2/3) ln²x`` structure extracted from
  the FR small-``x`` branch is a fit artifact of their rational
  approximation and fails below ``x ~ 1e-4`` — asserted here as a
  *negative* anchor (the exact kernel deviates from it).
* the muonic-hydrogen 2P–2S two-loop VP shift vs the published value
  (Laporta–Jentschura, arXiv:2403.07127, Eq. (74): irreducible 1.25298 +
  reducible 0.25495 = 1.50814 meV; consistent with Borie 2012) — the
  physics anchor that the kernel prefactor and spectral function are
  jointly correct.  Uses the reduced mass ``μ = m_μ m_p/(m_μ + m_p)``
  (the proton recoil is a 1 % effect, not optional at 1e-3 tolerance).
"""

from __future__ import annotations

import numpy as np
import pytest

from atomx.constants import ALPHA
from atomx.corrections.qed import (
    _ks_I_exact,
    _ks_kernel,
    _ks_spectral,
    kallen_sabry_potential,
)

HARTREE_EV = 27.211386245988
HARTREE_MEV = HARTREE_EV * 1.0e3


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


# FR-fit values, computed from the port above at fixed abscissae, in the
# window where the fit is valid (1e-2 <= x <= 2, rel ~5e-3).
@pytest.mark.parametrize(
    "x, expected",
    [
        (1.0e-2, 1.5625893263e01),
        (1.0e-1, 5.2432120560e00),
        (5.0e-1, 1.5209408259e00),
        (1.0e0, 6.3782850000e-01),
        (1.5e0, 3.1066838608e-01),
        (2.0e0, 1.5986901347e-01),
    ],
)
def test_kernel_matches_fullerton_rinker_fit(x, expected):
    """Exact spectral kernel vs the FR rational fit (external anchor).

    Tolerance 5e-3 relative: FR fitted coefficients to the exact
    function with stated accuracy ~1e-4, but their small-x branch
    truncates the ln-series, so slack is left at the small-x end.
    """
    assert _ks_kernel(x) == pytest.approx(expected, rel=5e-3)


# Exact-quadrature reference values (from _ks_I_exact, the defining
# integral) at abscissae where the FR fit has drifted out of tolerance:
# the fit reads -5.7 % at x = 5 and -22.6 % at x = 10 (it *under*estimates).
@pytest.mark.parametrize(
    "x, expected",
    [
        (5.0, 4.6281336152e-03),
        (1.0e1, 1.9484976992e-05),
    ],
)
def test_kernel_large_x_exact(x, expected):
    """Exact kernel vs quadrature anchors beyond the FR validity window."""
    assert _ks_kernel(x) == pytest.approx(expected, rel=1e-8)
    # and the FR fit is off by more than 5 % there (negative anchor: the
    # fit must not be trusted at large x, do not "fix" the kernel to it).
    fr = _fr_ks_kernel(x)
    assert abs(fr - expected) / expected > 0.05


def test_kernel_matches_defining_quadrature():
    """Spline table vs direct quadrature of the spectral integral."""
    for x in (1.0e-6, 1.0e-3, 0.1, 1.0, 10.0, 40.0, 100.0):
        assert _ks_kernel(x) == pytest.approx(_ks_I_exact(x), rel=1e-8)


def test_kernel_finite_at_zero():
    """The exact kernel is finite at x = 0 (no ln² singularity).

    The FR small-x branch ``2.4696105 + 0.2065365 ln x + (2/3) ln²x``
    diverges as x -> 0 and is a fit artifact of their rational
    approximation (it fails below x ~ 1e-4).  The exact spectral weight
    gives I_KS(0) = ∫_0^1 F_KS(v) dv ≈ 93.0719, finite.  The slope at
    0+ is *singular*, though (∫ F/√(1-v²) diverges): by x = 1e-8 the
    kernel has already drifted ~1e-4 below its x = 0 value, so the gate
    on the spline value there is slack (1e-3).
    """
    i0 = _ks_I_exact(0.0)
    assert i0 == pytest.approx(93.0719, rel=1e-4)
    # at x = 1e-8 the kernel is still finite and within 1e-3 of I(0) ...
    assert _ks_kernel(1.0e-8) == pytest.approx(i0, rel=1e-3)
    # ... while the FR ln²-structure overestimates it ~2.4x (negative
    # anchor: records the known failure of the fit, do not "fix" the
    # kernel to satisfy it).
    lx = np.log(1.0e-8)
    fr_structure = 2.4696105 + 0.2065365 * lx + (2.0 / 3.0) * lx * lx
    assert not np.isclose(_ks_kernel(1.0e-8), fr_structure, rtol=1e-3)


def test_spectral_decomposition_matches_kik():
    """Sanity: irreducible/reducible weights and small-v slope vs KIK."""
    from scipy.special import spence

    def li2(w):
        return float(spence(1.0 - w))

    v = 0.5
    w = (1 - v) / (1 + v)
    lp = np.log((1 + v) / (1 - v))
    braces = (
        (3 - v**2) * (1 + v**2)
        * (li2(-w) + 2 * li2(w) + lp * (1.5 * np.log((1 + v) / 2) - np.log(v)))
        + (11 / 16 * (3 - v**2) * (1 + v**2) + v**4 / 4) * lp
        + 1.5 * v * (3 - v**2) * np.log((1 - v**2) / 4)
        - 2 * v * (3 - v**2) * np.log(v)
        + (3 / 8) * v * (5 - 3 * v**2)
    )
    f_irr = v * braces / (1 - v**2)
    f_total = _ks_spectral(v)
    f_red = f_total - f_irr
    # reducible weight: KIK Eq. (9) recast against our prefactor.
    assert f_red == pytest.approx(
        -(1 / 6) * v * v * (1 - v * v / 3) / (1 - v * v)
        * (16 - 6 * v * v + 3 * v * (3 - v * v) * np.log((1 - v) / (1 + v))),
        rel=1e-12,
    )
    # small-v slope: F_KS -> (3 pi^2/4) v (both pieces are O(v^2) or higher
    # in the reducible part, so the slope is the irreducible one).
    assert _ks_spectral(1e-6) / 1e-6 == pytest.approx(3 * np.pi**2 / 4, rel=1e-5)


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
    """Physics anchor: two-loop VP shift of the muonic-hydrogen 2P–2S.

    Published value (Laporta–Jentschura, arXiv:2403.07127, Eq. (74);
    consistent with Borie 2012): irreducible 1.25298 meV + reducible
    0.25495 meV = 1.50814 meV for the 2P–2S splitting (the 2S state is
    pushed down; the interval opens by +1.50814 meV).  The muon orbits
    at the muonic Bohr scale with the *reduced* mass
    ``μ = m_μ m_p/(m_μ + m_p) = 185.84 m_e`` (using m_μ alone shifts the
    result by ~1 %); the polarized loop is e⁺e⁻, so the kernel argument
    is x = 2 m_e c r with r on the muonic scale.

    Evaluated with nonrelativistic μH densities (2S: |ψ|² with the
    4πr² measure; 2P: the |R_21|²r² radial probability).  The
    irreducible part alone contributes ~1.2530 meV to the interval.
    """
    from scipy.integrate import quad

    m_mu = 206.7682830
    m_p = 1836.15267389
    mu_red = m_mu * m_p / (m_mu + m_p)  # 185.84, in m_e units
    a = 1.0 / mu_red  # Bohr radius in a_0 units
    Z = 1

    def p2s(r):
        rho = r / a
        return 4.0 * np.pi * r * r * (1.0 / (32.0 * np.pi * a**3)) \
            * np.exp(-rho) * (2.0 - rho) ** 2

    def p2p(r):
        return r**4 / (24.0 * a**5) * np.exp(-r / a)

    e2s, _ = quad(lambda r: p2s(r) * kallen_sabry_potential(r, Z),
                  0.0, np.inf, epsrel=1e-10, limit=200)
    e2p, _ = quad(lambda r: p2p(r) * kallen_sabry_potential(r, Z),
                  0.0, np.inf, epsrel=1e-10, limit=200)
    split_mev = (e2p - e2s) * HARTREE_MEV
    assert split_mev == pytest.approx(1.50814, rel=1e-3)
    # component sanity (documented, not independently gated): the
    # irreducible part alone accounts for ~1.2530 meV of the interval.
    assert 1.4 < split_mev < 1.6
