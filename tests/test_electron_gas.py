"""Zero-temperature electron-gas self-energy checks in atomic units."""

from math import pi, sqrt

import numpy as np
import pytest
from scipy.integrate import quad

from atomx.scattering.electron_gas import on_shell_self_energy


def reference(p, kf, coefficient=3 / 5):
    """Numerically integrate the angular Cauchy principal value, Fock and residue."""
    wp2 = 4 * pi * (kf**3 / (3 * pi**2))
    a = coefficient * kf**2
    e = (p**2 - kf**2) / 2

    def radial(q, imag):
        w = sqrt(wp2 + a * q**2 + q**4 / 4)
        # |p-q|<=kF occupies cos(theta) in [m,1].
        m = min(1.0, (p**2 + q**2 - kf**2) / (2 * p * q))
        pole = (q * q / 2 + w) / (p * q)
        if imag:
            return -wp2 / (2 * w * p * q) if pole < m else 0.0

        electron = quad(lambda _: 1.0, -1, m, weight="cauchy", wvar=pole)[0] / (p * q)
        hole = quad(lambda mu: 1 / (p * q * mu - q * q / 2 + w), m, 1)[0]
        return (-(1 - m) + wp2 * (electron + hole) / (2 * w)) / pi

    # Locate possible changes of angular support independently.
    cuts = {0, p - kf, p + kf}
    for poly in ([p, a - p**2, 0, wp2], [0.25, 0, a, 0, wp2 - e**2]):
        cuts.update(v.real for v in np.roots(poly) if v.imag == 0 and v.real > 0)
    cuts = [*sorted(cuts), np.inf]

    def component(imag):
        return sum(
            quad(radial, left, right, args=(imag,), epsabs=1e-10, epsrel=1e-10)[0]
            for left, right in zip(cuts, cuts[1:], strict=False)
        )

    return complex(component(False), component(True))


@pytest.mark.parametrize("p,kf", [(0.8, 0.8), (1.4, 1), (1.7, 1), (4, 1), (1.5, 0.6)])
def test_direct_cauchy_and_occupied_exchange(p, kf):
    np.testing.assert_allclose(
        on_shell_self_energy(p, kf), reference(p, kf), atol=2e-9, rtol=0
    )


def test_emission_threshold_and_fermi_limit():
    # At kF=1 the onset occurs at q=p-1. Ω(p-1)=(p²-1)/2.
    q = np.roots([1, 0.4, 0, -4 / (3 * pi)]).real.max()
    assert q == pytest.approx(0.639096558315618)
    p0 = 1 + q
    values = on_shell_self_energy([1, 1 + 1e-10, 1.6, p0 - 1e-9, p0, p0 + 1e-9, 2], 1.0)
    assert abs(values[0] - values[1]) < 1e-9
    assert values[0].real < -1 / pi
    # 1.6²/2-EF exceeds ωp, but momentum conservation and Pauli blocking matter.
    np.testing.assert_array_equal(values[:5].imag, 0)
    assert values[6].imag < values[5].imag < 0
    assert abs(values[3].real - values[5].real) < 1e-7


def test_broadcast_and_dilute_gas():
    kf = np.array([[0.01], [0.5], [2.0]])
    p = kf * np.array([1, 3, 5])
    values = on_shell_self_energy(p, kf)
    assert values.shape == p.shape and values.dtype == np.complex128
    assert np.all(values.imag <= 0)
    assert values[0, 1].imag == 0
    assert np.all(values[:, 2].imag < 0)
    # Both recoil roots are below the Pauli cap in this low-density case.
    np.testing.assert_allclose(
        on_shell_self_energy(0.043, 0.01), reference(0.043, 0.01), atol=2e-9, rtol=0
    )


@pytest.mark.parametrize(
    "p,kf", [(0.9, 1), (-1, -1), (np.inf, 1), (1, np.nan), (1, 0), (1j, 1), ([], 1)]
)
def test_reject_invalid_momenta(p, kf):
    with pytest.raises(ValueError, match="momenta"):
        on_shell_self_energy(p, kf)


@pytest.mark.parametrize("p,kf", [(0.8, 0.8), (1.4, 1), (1.7, 1), (4, 1), (1.5, 0.6)])
def test_thomas_fermi_against_angular_integrals(p, kf):
    from atomx.scattering.many_pole import many_pole_self_energy

    w = sqrt(4 * kf**3 / (3 * pi))
    np.testing.assert_allclose(
        many_pole_self_energy(p, kf, [w], [1.0], dispersion="thomas_fermi"),
        reference(p, kf, 1 / 3),
        atol=2e-9,
        rtol=0,
    )
    with pytest.raises(ValueError, match="dispersion"):
        many_pole_self_energy(p, kf, [w], [1.0], dispersion="unknown")
