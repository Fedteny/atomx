"""The continuation must fill the requested mesh and preserve both spinor components."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

import atomx.numerics.shooting.dirac_continuum as continuum
from atomx.constants import C
from atomx.numerics.shooting.dirac_integrator import _doutw_coulomb_tail


@pytest.mark.parametrize("distortion", [0., .09])
def test_rejected_last_step_fills_every_output(distortion):
    # 58c2b143 left point 32 unwritten when the terminal step was rejected.
    i = np.arange(33)
    r = 100 + .035*(i + distortion*i*(i-1)/(32*31))
    p, q = np.full((2, len(r)), np.nan)
    p[0], q[0] = 1., 0.
    _doutw_coulomb_tail(7350., 1.e-11, -1., r, 0, -1., p, q)
    assert np.isfinite([p, q]).all()

    def rhs(x, y):
        kinetic = (7350.+1./x)/C
        return y[0]/x+(2*C+kinetic)*y[1], -y[1]/x-kinetic*y[0]

    independent = solve_ivp(rhs, (r[0], r[-1]), [1., 0.], method="DOP853",
                            t_eval=r, rtol=2.e-13, atol=1.e-14)
    assert independent.success
    np.testing.assert_allclose([p, q], independent.y, atol=2.e-10, rtol=0.)


def test_dense_interior_at_independent_radii_and_core_rescaling():
    # Off-knot radii are intentionally unrelated to quadrature/interpolation
    # nodes. A large seed triggers rescaling including the pre-existing core.
    r = np.r_[0., .5, 2., 2.001, 2.+np.geomspace(.00117, 8., 1003)]
    p, q = np.full((2, len(r)), np.nan)
    p[:3], q[:3] = [0., 40., 200.], [0., .3, .5]
    _doutw_coulomb_tail(2., 1.e-11, 2., r, 2, -3., p, q)
    assert 0. < p[2] < 100.
    scale = p[2]/200.
    np.testing.assert_allclose([p[1], q[1]], scale*np.array([40., .3]), rtol=1.e-14)

    def rhs(x, y):
        kinetic = (2.+3./x)/C
        return -2*y[0]/x+(2*C+kinetic)*y[1], 2*y[1]/x-kinetic*y[0]

    independent = solve_ivp(rhs, (r[2], r[-1]), [1., .5/200.], method="DOP853",
                            t_eval=r[2:], rtol=2.e-13, atol=1.e-15)
    assert independent.success
    actual = np.array([p[2:], q[2:]]) / p[2]
    for component, ref in zip(actual, independent.y, strict=True):
        assert np.max(np.abs(component-ref)) < 2.e-10*np.max(np.abs(ref))


@pytest.mark.parametrize("kappa", [-1, 1, -3, 5])
def test_screened_spinor_and_signed_phase_match_interval_sweep(kappa):
    # The residual-charge hint sets the mesh only. The tail is the actual
    # final VINT value, here -17 rather than -1.
    def potential(r):
        return -(17.+9.*np.exp(-r/.3))/r

    prep = continuum._prepare_potential(potential, 40., 5000, 1.)
    baseline = continuum._solve_prepared(prep, 10., kappa, 1.e-10, wide_tail=False)
    actual = continuum.solve_dirac_continuum_shooting(
        10., kappa, potential, r_max=40., n_grid=5000, Z_residual=1.)
    np.testing.assert_array_equal(actual[0], baseline[0])
    for index in (1, 2):
        ref = baseline[index]
        assert np.max(np.abs(actual[index]-ref)) < 1.e-8*np.max(np.abs(ref))
    assert abs(np.angle(np.exp(1j*(actual[3]-baseline[3])))) < 1.e-8


def test_vint_endpoint_only_never_coalesces_nonconstant_intervals(monkeypatch):
    def fail(*args):
        pytest.fail("continued inside a varying spline")

    monkeypatch.setattr(continuum, "_doutw_coulomb_tail", fail)
    prep = continuum._prepare_potential(lambda r: -(1.+1./(1.+r))/r, 40., 4000, 1.)
    assert prep[-2][-2] < len(prep[2])-1
    continuum._solve_prepared(prep, 10., -1, 1.e-10)

    # Even a very small nonzero terminal slope violates the matching contract.
    bad = list(prep)
    bad[3] = bad[3].copy()
    bad[3][-1] = 1.e-18
    with pytest.raises(RuntimeError, match="Coulomb tail"):
        continuum._solve_prepared(bad, 10., -1, 1.e-10)


def test_divergent_tail_fails_two_component_matching(monkeypatch):
    def corrupt(*args):
        _doutw_coulomb_tail(*args)
        args[-1][-1] += 1.e-3

    monkeypatch.setattr(continuum, "_doutw_coulomb_tail", corrupt)
    with pytest.raises(RuntimeError, match="matching is unconverged"):
        continuum.solve_dirac_continuum_shooting(1., -1, lambda r: -1./r, n_grid=5000)


def test_nonadvancing_step_raises():
    p, q = np.ones((2, 2))
    with pytest.raises(FloatingPointError, match="cannot advance"):
        _doutw_coulomb_tail(1., 1.e-10, -1., np.ones(2), 0, -1., p, q)
    # Rounding a rejected single-ulp step down by half can alias its end.
    left = np.nextafter(1., 2.)
    right = np.nextafter(left, 2.)
    assert left + (right-left)*.5 == right
    with pytest.raises(FloatingPointError, match="cannot reduce"):
        _doutw_coulomb_tail(1.e30, 1.e-10, -1., np.array([left, right]), 0, -1., p, q)


def test_batch_option_and_sparse_high_energy_mesh_keep_interval_path(monkeypatch):
    def fail(*args):
        pytest.fail("wide tail was disabled or uneconomic")

    monkeypatch.setattr(continuum, "_doutw_coulomb_tail", fail)
    requests = [(-1, 1.), (1, 3.), (-2, 4.)]

    def potential(r):
        return -1./r

    with continuum.DiracContinuumBatch(potential, wide_tail=False, workers=2) as batch:
        _, waves = batch.solve_many(requests)
    for kappa, energy in requests:
        _, p, q, _ = continuum.solve_dirac_continuum_shooting(
            energy, kappa, potential, wide_tail=False)
        np.testing.assert_array_equal(waves[kappa, energy], [p, q])
    continuum.solve_dirac_continuum_shooting(7350., -1, potential, n_grid=300)
