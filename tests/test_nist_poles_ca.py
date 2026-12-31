"""Parent-energy dispersion, spectator decomposition and matched Ca photons."""

import json

import numpy as np
import pytest
from scipy.integrate import quad

from atomx.properties.transitions.parent_energy import LinearDensity
from docs.nist_poles import ca


def test_hilbert_transform_including_endpoints_and_exact_knots():
    e = np.array([0.018, 0.093, 0.28, 0.58, 0.95])
    b = LinearDensity(e, np.ones(len(e)))
    y = np.array([0.2, -0.7, 0.54, 0.02, -0.09])
    rho = (y * b.scale) ** 2

    def density(x):
        return np.interp(x, b.nodes, np.r_[rho, 0.0])

    for t in (1.0e-6, 0.018, 0.053, 0.093, 0.132, 0.28, 0.58, 0.602):
        # Independently integrate the subtracted spectral measure, including
        # the finite Coulomb density from zero to the first positive root.
        z = density(t)
        edges = np.unique(np.r_[0.0, b.nodes, t])
        integral = sum(
            quad(lambda x, z=z, t=t: (density(x) - z) / (x - t), a, c)[0]
            for a, c in zip(edges[:-1], edges[1:], strict=True)
        )
        integral += z * np.log((b.nodes[-1] - t) / t)
        value = b.matrix([t], y[None, :])[:, 0, 0]
        np.testing.assert_allclose(
            value, [-integral, 2 * np.pi * z], atol=2e-11, rtol=1e-11
        )
    np.testing.assert_array_equal(b.matrix([0.0], y[None, :]), np.zeros((2, 1, 1)))
    with pytest.raises(ValueError):
        b.matrix([e[-1]], y[None, :])
    with pytest.raises(ValueError):
        LinearDensity(e, np.zeros_like(e))


def test_degenerate_rotation_standing_wave_gauge_and_threshold():
    e = np.array([0.02, 0.05, 0.11, 0.16, 0.27, 0.38])
    t = [0.07, 0.07, -0.01]
    x = np.random.default_rng(23).normal(size=(3, len(e)))
    q = np.array([[0.6, 0.8, 0.0], [-0.8, 0.6, 0.0], [0.0, 0.0, 1.0]])
    signs = np.array([1.0, -1.0, 1.0, -1.0, -1.0, 1.0])
    base = LinearDensity(e, np.ones_like(e))
    b = base.matrix(t, x)
    other = LinearDensity(e, signs)
    np.testing.assert_allclose(
        other.matrix(t, (q @ x) * signs), q @ b @ q.T, atol=1e-12
    )
    np.testing.assert_array_equal(b[1, 2], np.zeros(3))
    assert abs(b[1, 0, 1]) > 1
    assert np.linalg.eigvalsh(b[1])[0] >= -1e-12
    assert abs(b[0, 0, 2]) > 1e-5


def test_spectator_equals_explicit_sum_over_orthogonal_channels():
    e = np.array([0.03, 0.08, 0.16, 0.29, 0.41, 0.92])
    b = LinearDensity(e, np.ones_like(e))
    x = np.array([[0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])
    projector = x.T @ x
    a = np.arange(len(e))[None, :] + 0.4
    t = np.array([0.09, 0.38, 0.15])
    direct = sum(b.matrix(t, y[:, None] * a) for y in x)
    np.testing.assert_allclose(b.matrix(t, a, spectator=projector), direct, atol=1e-12)
    with pytest.raises(ValueError):
        b.matrix(t, a, spectator=2 * projector)
    with pytest.raises(ValueError):
        b.matrix(t, a)


def snapshot():
    return json.loads(ca.OUT.read_bytes())


def test_all_parents_photons_and_dynamic_openings():
    data = snapshot()
    report = ca.replay(data)
    assert report == data["report"]
    assert report["numerical"] and report["outer_pass"]
    cases = report["counts"]["200"]
    assert sum(r["parents"] for r in cases.values()) == 1240
    assert cases["M1"]["new"] > 0 and cases["M1"]["lost"] > 0
    assert all(row["new"] > 0 for row in cases.values())
    spectrum = data["cases"]["200"]["spectra"]["refined_3"]
    assert len(spectrum["spectrum"]["density_per_eV"]) == 6001
    assert min(spectrum["spectrum"]["density_per_eV"]) >= 0
    assert abs(sum(spectrum["areas"].values()) + spectrum["auger"] - 1) < 1e-8
    data["cases"]["200"]["spectra"]["previous_3"]["beta_eV"] += 0.1
    with pytest.raises(ValueError, match="static comparison"):
        ca.replay(data)


@pytest.mark.parametrize("test", ["alpha", "widths"])
@pytest.mark.xfail(
    strict=True,
    reason="Ca absolute energies and CaF2 component widths remain outside the joint gates",
)
def test_ca_experiment(test):
    assert snapshot()["report"]["checks"]["200"][test]
