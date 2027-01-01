"""Metric, radial phase, E1 normalization and space controls for the fixed-host replay."""

import json

import numpy as np
import pytest

from atomx.constants import HARTREE_CM1
from docs.branch_physics import ce_grid128 as grid


def test_metric_in_native_ao_coordinates():
    rng = np.random.default_rng(38)
    a = rng.standard_normal((18, 18))
    s = a.T @ a + np.eye(18)
    c = np.linalg.solve(np.linalg.cholesky(s).T, np.eye(18)[:, :12])
    assert grid._metric(c, s) < 1e-12
    with pytest.raises(ArithmeticError, match="metric"):
        grid._metric(0.99 * c, s)
    with pytest.raises(ValueError, match="real"):
        grid._metric(c.astype(complex), s)


def test_doublet_weights_and_unitary_gauge():
    # Exact, gapped, paired levels, both spin partners active in two polarizations.
    levels = np.repeat(np.arange(12) * 0.02, 2)
    dip = np.zeros((3, 24, 24))
    dip[0, 14, 0] = dip[0, 0, 14] = 1
    dip[1, 15, 1] = dip[1, 1, 15] = 2
    # A complex basis change in f and d separately preserves all doublet sums.
    rng = np.random.default_rng(46)
    u = np.zeros((24, 24), dtype=complex)
    for section in (slice(0, 14), slice(14, 24)):
        shape = u[section, section].shape
        u[section, section] = np.linalg.qr(
            rng.normal(size=shape) + 1j * rng.normal(size=shape)
        )[0]
    h = u.conj().T @ np.diag(levels) @ u
    mu = u.conj().T @ dip @ u
    result = grid._bands(np.zeros(4), h, mu)
    np.testing.assert_allclose(
        result["bands_cm1"], levels[14::2] * HARTREE_CM1, rtol=1e-13
    )
    np.testing.assert_allclose(
        result["oscillator_strength"], [5 * levels[14] / 3, 0, 0, 0, 0], atol=1e-14
    )
    signs = np.repeat([-1, 1, 1, -1], [6, 8, 4, 6])
    gauge = signs[:, None] * signs
    alt = grid._bands(np.zeros(4), h * gauge, mu * gauge)
    np.testing.assert_allclose(
        alt["oscillator_strength"], result["oscillator_strength"], atol=1e-14
    )
    h[0, 0] += 0.001
    with pytest.raises(ArithmeticError, match="doublets"):
        grid._bands(np.zeros(4), h, mu)


@pytest.mark.parametrize("change", ["space", "poles", "dimension", "state", "residual"])
def test_radial_budget_and_residuals(change):
    ion = json.loads(grid.ce_shells.BASE.read_bytes())["ion"]
    assert grid._audit(ion, 126)[0] == 0
    if change == "space":
        ion["cutoff_Ha"] += 1
    if change == "poles":
        ion["states"][0]["poles"] += 45_000_001 - ion["pole_slots"]
        ion["pole_slots"] = 45_000_001
    if change == "dimension":
        ion["ph_dimensions"][1] = 2501
    if change == "state":
        ion["states"][0]["key"] = [4, -4]
    if change == "residual":
        ion["states"][0]["residual_Ha"] = -1e-9
    with pytest.raises(ValueError, match="Ce IV"):
        grid._audit(ion, 126)
