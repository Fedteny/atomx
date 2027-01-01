"""Independent radial and angular tests for the YAG sensitivity calculations."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import eval_legendre

from atomx.reference_data import spectra
from docs.branch_physics import ce_yag, penetration, transfer
from scripts.experimental_sources import ce_n2


def test_rank_one_on_each_side_and_even_odd_interference():
    r = np.array([0.25, 0.95, 1.05, 2.5])
    partial = penetration.partial(r, 1.0, 1)
    u0, u2 = ce_yag._kernels(r, 1.0)
    np.testing.assert_allclose(partial[:, 0], u0, atol=1e-14, rtol=0)
    np.testing.assert_allclose(partial[:, 2], u2, atol=1e-14, rtol=0)
    np.testing.assert_allclose(partial[:, [1, 3, 4, 5, 6]], 0.0, atol=1e-14, rtol=0)
    # At the forward pole the field for the first two ranks is
    # -2r-3r² inside and 1/r²+2/r³ outside. At the back pole only rank 1 flips.
    s = penetration.partial(r, 1.0, 2)
    odd = np.where(r < 1.0, -2 * r, 1 / r**2)
    even = np.where(r < 1.0, -3 * r * r, 2 / r**3)
    for sign in (1, -1):
        np.testing.assert_allclose(
            s @ (sign ** np.arange(7)),
            0.5 * (even + sign * odd) ** 2,
            rtol=0,
            atol=2e-13,
        )


@pytest.mark.parametrize("potential", [False, True])
def test_sphere_integrals_across_penetration(potential):
    a, R = 2.3, 4.4
    radii = np.array([0.2, R - a, R, R + 0.5, R + a, 10.0])
    result = penetration.sphere(radii, R, a, 24, potential=potential)
    for r, coeffs in zip(radii, result, strict=True):
        for k in (0, 1, 2, 6):

            def integrand(u, r=r, k=k):
                center = np.array([0, 0, R])
                d = center - r * np.array([np.sqrt(1 - u * u), 0, u])
                distance = np.linalg.norm(d)
                if potential:
                    v = (
                        1 / distance
                        if distance >= a
                        else (3 - (distance / a) ** 2) / (2 * a)
                    )
                else:
                    field = center / R**3 - d / max(a, distance) ** 3
                    v = field @ field / 2
                return (k + 0.5) * v * eval_legendre(k, u)

            expected = quad(
                integrand,
                -1,
                1,
                points=[(r * r + R * R - a * a) / (2 * r * R)],
                epsabs=1e-13,
            )[0]
            assert coeffs[k] == pytest.approx(expected, abs=1e-12, rel=0)
    with pytest.raises(ValueError, match="origin"):
        penetration.sphere(radii, R, R, 24, potential=potential)


def test_transfer_requires_registered_sample_and_axis(tmp_path):
    db = tmp_path / "changed.sqlite"
    rows = list(ce_n2.positions())
    rows[-1][0]["conditions"]["approximate"] = False
    spectra.create(db, rows)
    with pytest.raises(ValueError, match="observation changed"):
        transfer.observations(db)
    with pytest.raises(ValueError, match="energy order"):
        transfer._score_pair([3, 2], {})
