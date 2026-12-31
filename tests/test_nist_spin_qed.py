"""External SE blocks, phase covariance, finite-nuclear screening and replay."""

import json

import numpy as np
import pytest

from atomx.constants import C
from atomx.corrections.qedmod import get_backend, shabaev
from atomx.numerics.radial_workspace import make_grid_workspace
from atomx.properties.transitions import k_emission as ke
from atomx.properties.transitions import kl_corrections as kl
from docs.nist_spin import oracle, qed
from docs.non_xas import xes


@pytest.mark.parametrize("z", [z for z, _, _ in xes.PANEL.values()] + [3, 54, 92, 120])
def test_independent_qedmod_signed_probes(z):
    archive = json.loads((qed.HERE / "oracle.json").read_bytes())
    archive.update(json.loads((qed.HERE / "limits.json").read_bytes()))
    blocks = archive[str(z)]["block_Ha"]
    assert set(map(int, blocks)) == set(oracle.CHANNELS)
    assert max(oracle.errors(z, blocks).values()) < 5e-3


def test_operator_phase_covariance(monkeypatch):
    from atomx.methods import hydrogenic_reference as h

    backend = get_backend("shabaev")
    r = np.geomspace(1e-7, 4.0, 2101)
    ws = make_grid_workspace(r, np.gradient(r))
    a, b = oracle.probes(r, 10, -1)

    def matrix():
        return backend.radial_matrix([(*a, -1), (*b, -1)], ws, 10)

    expected = matrix()
    solve = h.hydrogenic_dirac_wavefunction

    def flipped(n, k, z):
        p, q, w, e = solve(n, k, z)
        phase = (-1) ** (n + 1)
        return phase * p, phase * q, w, e

    monkeypatch.setattr(h, "hydrogenic_dirac_wavefunction", flipped)
    shabaev._projector_set.cache_clear()
    try:
        np.testing.assert_allclose(matrix(), expected, rtol=1e-10, atol=1e-14)
        a *= -1
        np.testing.assert_allclose(
            matrix(), expected * [[1, -1], [-1, 1]], rtol=1e-10, atol=1e-14
        )
    finally:
        shabaev._projector_set.cache_clear()


@pytest.mark.parametrize("k", oracle.CHANNELS)
def test_local_moment(k):
    # A non-reference spinor sees the physical exponential, not rV.
    z = 10
    n = abs(k) + int(k > 0)
    r = np.geomspace(1e-10, 30.0, 10001)
    p = r**n * np.exp(-0.9 * z * r / n)
    w = np.gradient(r)
    p /= np.sqrt(np.sum(w * p * p))
    rate = 1.8 * z / n
    bare = shabaev._interpolate_se_f(z, n, k) * z**4 / (np.pi * C**3 * n**3)
    exact = bare * ((2 * z / n + C) / (2 * z / n) * rate / (rate + C)) ** (2 * n + 1)
    local = get_backend("shabaev_local")
    orbit = [(p, 0 * p, 1.0, k, "probe")]
    value = local.compute(
        orbit, make_grid_workspace(r, w), z, use_dirac_reference=False
    ).E_SE
    assert value == pytest.approx(exact, rel=1e-9, abs=1e-15)


def test_hydrogenic_screening_and_normalization():
    z, mass, config = xes.PANEL["Ne"]
    shells = ke._parent(z, config)
    method = ke.DiracFock(
        nuclear=ke.NuclearModel.FERMI,
        nuclear_mass_number=mass,
        basis_order=11,
        breit=True,
        qed=True,
        core_hole_stationary=True,
    )
    result, old = ke._state(z, shells, "K", method, 120)
    row = kl.radiative_terms(result)
    qed.validate({**old, **row}, old)
    state = json.loads((qed.HERE / "qed.json").read_bytes())["cases"]["Ne"]["120"]["K"]
    assert row["se_Ha"] == pytest.approx(state["se_Ha"], rel=1e-7)
    ws = result._bsp_data
    occ = [
        (p, q, s.occupation, s.kappa, s.label)
        for s, p, q, _ in kl._references(z, mass, shells, ws)
    ]
    ref = kl._terms(z, old["nucleus"], shells, occ, ws)
    for orbital in ref["orbitals"].values():
        assert orbital["welton_Ha"] == pytest.approx(orbital["bare_Ha"], rel=1e-13)
    occ[0][0][:] *= 2
    with pytest.raises(ValueError, match="unnormalized"):
        kl._terms(z, old["nucleus"], shells, occ, ws)


def test_replay_rejects_inconsistent_overlap_and_state():
    saved = json.loads((qed.HERE / "qed.json").read_bytes())
    assert qed.replay(saved)["max_screening_ratio_change"] < 1e-5
    row = saved["cases"]["Kr"]["120"]["L3"]
    row["orbitals"]["2p3/2"]["overlap"] *= 1.01
    with pytest.raises(ValueError, match="Welton screening"):
        qed.replay(saved)
