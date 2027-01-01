"""Independent singlet determinant controls for moving particles."""

import numpy as np
import pytest
from test_ce_orbital import _args, _fci
from test_ce_orbital import h8 as h8

from docs.branch_physics import ce_mobile, ce_orbital


@pytest.mark.parametrize("pairs", [2, 3])
@pytest.mark.parametrize("responsive", [False, True])
def test_full_singlet_derivatives_and_cross_particle_overlap(h8, responsive, pairs):
    mf, occ, vir, d, bath = _args(h8, responsive)
    fixed = ce_orbital._Chart(mf, occ, vir, d, bath, pairs)
    model = ce_mobile._Mobile(fixed, fixed.initial)
    oracle = _fci(mf, model, bath)
    x = model.initial + np.random.default_rng(994).normal(0, 0.045, len(model.initial))
    e, g = model.value(x)
    overlap, mu = model.observe(x)
    ref, expected, dipole = oracle(x)
    assert e == pytest.approx(ref, abs=1e-11, rel=0)
    assert overlap == pytest.approx(expected, abs=1e-11, rel=0)
    np.testing.assert_allclose(mu, dipole, atol=1e-11, rtol=0)
    step = 2e-6
    numeric = [
        (oracle(x + v)[0] - oracle(x - v)[0]) / (2 * step)
        for v in step * np.eye(len(x))
    ]
    np.testing.assert_allclose(g, numeric, atol=1e-8, rtol=0)


def test_nested_block_and_moving_stationarity(h8):
    mf, occ, vir, d, bath = _args(h8, True)
    fixed = ce_orbital._Chart(mf, occ, vir, d, bath, 3)
    blocked = ce_mobile._blocked(fixed)
    xb, _ = ce_orbital._stationary(blocked)
    x = np.r_[
        xb[: blocked.oz.size],
        np.column_stack((xb[blocked.oz.size :], np.zeros(len(blocked.cx)))).ravel(),
    ]
    assert fixed.value(x)[0] == pytest.approx(blocked.energy, abs=1e-12, rel=0)
    start, _ = ce_orbital._stationary(fixed)
    model = ce_mobile._Mobile(fixed, start)
    assert model.value(model.start)[0] == pytest.approx(fixed.energy, abs=1e-12, rel=0)
    root = ce_mobile._stationary(model)
    ref, overlap, dipole = _fci(mf, model, bath)(root)
    assert model.energy == pytest.approx(ref, abs=1e-11, rel=0)
    assert model.energy < fixed.energy < blocked.energy
    final, mu = model.observe(root)
    assert final == pytest.approx(overlap, abs=1e-11, rel=0)
    np.testing.assert_allclose(mu, dipole, atol=1e-11, rtol=0)
    # Every coordinate of the small restricted manifold is included here.
    step = 2e-6
    hessian = np.column_stack(
        [
            (model.value(root + t)[1] - model.value(root - t)[1]) / (2 * step)
            for t in step * np.eye(len(root))
        ]
    )
    np.testing.assert_allclose(hessian, hessian.T, atol=1e-8, rtol=0)
    assert np.linalg.eigvalsh(hessian)[0] > 0


def test_nesting_and_phase(h8):
    mf, occ, vir, d, bath = _args(h8, True)
    a, b = (ce_mobile.evaluate(mf, occ, vir, sign * d, bath) for sign in (1, -1))
    rng = np.random.default_rng(630)
    u, v = (np.linalg.qr(rng.normal(size=(4, 4)))[0] for _ in range(2))
    rotated = ce_mobile.evaluate(mf, occ @ u, vir @ v, u.T @ d @ v, bath)
    assert rotated["energy_eV"] == pytest.approx(a["energy_eV"], abs=1e-11, rel=0)
    np.testing.assert_allclose(
        rotated["transition_dipole_au"], a["transition_dipole_au"], atol=1e-8, rtol=0
    )
    assert a["spectator_blocking_eV"] > 0
    assert a["third_promotion_eV"] < 0
    assert a["release_eV"] < 0
    assert a["energy_eV"] == pytest.approx(
        a["joint2"]["energy_eV"]
        + a["spectator_blocking_eV"]
        + a["third_promotion_eV"]
        + a["release_eV"],
        abs=1e-11,
        rel=0,
    )
    assert a["energy_eV"] == pytest.approx(b["energy_eV"], abs=1e-11, rel=0)
    assert a["particle_gradient_Ha"] < 1e-8 < a["fixed_particle_gradient_Ha"]
    np.testing.assert_allclose(
        a["transition_dipole_au"],
        -np.asarray(b["transition_dipole_au"]),
        atol=1e-8,
        rtol=0,
    )


def test_anchor_loss_and_invalid_nesting(h8):
    mf, occ, vir, d, bath = _args(h8, False)
    fixed = ce_orbital._Chart(mf, occ, vir, d, bath, 2)
    with pytest.raises(ValueError, match="three particle"):
        ce_mobile._blocked(fixed)
    model = ce_mobile._Mobile(fixed, fixed.initial)
    x = model.initial.copy()
    x[fixed.oz.size] += 100
    with pytest.raises(ArithmeticError, match="bright"):
        model.track(x)
