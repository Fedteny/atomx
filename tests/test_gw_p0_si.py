"""Independent finite-q degeneracy, moment and velocity checks."""

import json
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from atomx.embedding.density_vertices import transition_density_q
from atomx.methods import finite_q as fq
from atomx.methods import gw_moments as gm
from atomx.methods.gw_moments_batch import density
from docs.gw_p0 import si, si_batch, si_projector, si_report


def test_grouped_signed_degenerate_fields():
    rng = np.random.default_rng(145)
    d = np.array([1, -1, 1, 2, -1, 1 + 1e-11, -3, 1, 2])
    r = rng.normal(size=(len(d), 4)) + 1j * rng.normal(size=(len(d), 4))
    z = [0j, 0.121 + 0.02j, 2 + 0.2j]
    a = fq.SignedPoles(d, r)
    b = gm.GroupedPoles(d, r)
    for tile in (1, 4, 15):
        assert_allclose(a.evaluate(z), b.evaluate(z, tile=tile), rtol=1e-13, atol=1e-13)
    with pytest.raises(ValueError):
        b.evaluate(z, tile=0)
    with pytest.raises(ValueError):
        b.evaluate([-0.1j])


def _synthetic():
    # At each k the occupied plane wave has p=k. The periodic nonlocal
    # translation has eigenvalue lambda*cos(3p), including at shifted p.
    k = np.array([[0.0, 0.0, 0.0], [1 / 3, 0, 0], [-1 / 3, 0, 0]])
    g = np.arange(-3, 4)[:, None] * np.array([1, 0, 0])

    def trace(block, b, shift, nocc):
        p = (block.k_fractional @ b + shift)[0]
        return 0.02 * np.cos(3 * p)

    def load(i):
        p = (g + k[i])[:, 0]
        energies = p**2 / 2 + 0.02 * np.cos(3 * p)
        order = energies.argsort()
        return fq.BlochBlock(k[i], energies[order], g, np.eye(len(p))[order, None])

    return dict(
        mesh=(3, 1, 1),
        k_fractional=k,
        reciprocal=np.eye(3),
        q_fractional=k[1],
        load=load,
        nocc=1,
        spin_multiplicity=2,
    ), trace


def test_bloch_nonlocal_moment_uses_both_time_orders_and_unweighted_trace():
    args, trace = _synthetic()
    model = gm.scalar_head(**args, nonlocal_trace=trace)
    q = args["q_fractional"][0]
    expected = 0.04 * (np.cos(1) - 1) * (1 + 2 * np.cos(1)) / (3 * q * q)
    assert_allclose(model.nonlocal_ratio, expected, rtol=0, atol=1e-15)
    explicit = model.projection(0.85)
    assert_allclose(
        explicit.polarization.moments()[1][0, 0], model.target_ha2, rtol=1e-14
    )
    reference = fq.build_screening(fields=np.zeros((1, 3), int), **args)
    z = [0j, 1j, 0.5 + 0.1j]
    assert_allclose(explicit.solve(z).epsilon, reference.solve(z).epsilon, atol=1e-13)
    assert model.nonlocal_ratio < 0
    with pytest.raises(ValueError):
        model.projection(1e4)
    with pytest.raises(ValueError):
        gm.scalar_head(**args, nonlocal_trace=lambda *x: np.nan)


def test_known_missing_poles_and_static_bounds():
    # One resolved transition at 1 Ha (weight .5). The unresolved
    # transitions at 4 Ha and 6 Ha have equal weight .5 per branch.
    a = gm.Head(
        np.array([0.5, 0, 0]),
        np.eye(3),
        np.array([1.0, -1]),
        np.ones(2),
        np.full(2, 0.5),
        occupied_overlap_ha=42.5,
        total_norm_ha=44.0,
        nonlocal_ratio=0.0,
        guard_ha=7.0,
    )
    model, tail = a.reciprocal_tail(3.0)
    assert tail.energy_ha == pytest.approx(5.0)
    np.testing.assert_array_equal(model.polarization.energy_ha[:2], [-1.0, 1.0])
    assert_allclose(model.polarization.moments()[1], 11.0, atol=1e-14)
    lo, hi = tail.static_bounds
    assert lo < 1 / 4 + 1 / 6 < hi
    with pytest.raises(ValueError, match="branch"):
        replace(a, residues_ha=np.array([0.5, 0.4])).reciprocal_tail(3.0)
    with pytest.raises(ValueError, match="threshold"):
        a.reciprocal_tail(5.5)


def _block(seed, nb, npw):
    rng = np.random.default_rng(seed)
    g = np.indices((3, 3, 3)).reshape(3, -1).T
    g = rng.permutation(g - 1)[:npw]
    c = np.linalg.qr(rng.normal(size=(npw, nb)) + 1j * rng.normal(size=(npw, nb)))[0].T
    return fq.BlochBlock(np.zeros(3), np.arange(nb, dtype=float), g, c[:, None, :])


def test_rectangular_gather_tiles_complex_zero_and_sparse_fallback():
    a = _block(42, 8, 23)
    b = _block(900, 2, 19)
    for delta in [
        np.array([[1, -1, 0], [0, 0, 0], [1, 0, -1], [3, 1, 0]]),
        np.array([[0, 0, 0], [10**6, 0, 0]]),
    ]:
        want = transition_density_q(
            a.coefficients[:, 0],
            b.coefficients[:, 0],
            a.miller,
            b.miller,
            delta,
            wrap=np.zeros(3, int),
        )
        assert not np.any(want[:, :, -1])
        for budget in (23 * 2 * 16, 2**20):
            assert_allclose(
                density(a, b, delta, max_bytes=budget), want, atol=2e-15, rtol=0
            )
    with pytest.raises(MemoryError):
        density(a, b, delta, max_bytes=1)
    with pytest.raises(ValueError):
        density(a, b, delta + 0.5)


def test_cycles_of_unequal_bands_against_independent_scalar_kernel():
    args, _ = _synthetic()
    k = args["k_fractional"]

    def load(i):
        x = _block(i, 5 + i, 18 + i)
        return replace(x, k_fractional=k[i], energy_ha=x.energy_ha + 0.03 * i)

    args.update(load=load, nocc=2, fields=np.array([[0, 0, 0], [1, 1, -1], [0, 0, 1]]))
    a = fq.build_screening(**args)
    b = si_batch.build(**args)
    assert_allclose(a.polarization.rows, b.polarization.rows, atol=1e-15, rtol=0)
    assert_allclose(
        a.solve([0, 0.4 + 0.07j]).w, b.solve([0, 0.4 + 0.07j]).w, atol=1e-13
    )


def test_independent_projector_velocity_and_origin(tmp_path):
    # Synthetic two-channel radial quadrature. Includes p=0, atom phases,
    # unlike strengths, and both signs of the k derivative.
    r = np.linspace(0.0, 4.0, 151)
    kb = si_projector.Silicon(
        si_projector._radial(
            r, np.full_like(r, r[1]), np.array([r, r**2]) * np.exp(-r * r)
        ),
        np.array([1.2, 0.8, 0.8, 0.8]),
    )
    a = _block(15, 8, 27)
    assert si.audit_velocity(kb, a, np.eye(3)) < 1e-9
    assert np.max(abs(kb.velocity(a, np.eye(3)))) > 1e-4
    path = tmp_path / "changed.UPF"
    path.write_text("unknown")
    with pytest.raises(ValueError, match="pinned"):
        si_projector.read(path)


@pytest.fixture(scope="module")
def archived_si():
    data = json.loads(si_report.ARCHIVE.read_bytes())
    return data, si_report.verify(data)


def test_si_absolute_sum_and_matrix_equivalence(archived_si):
    data, audit = archived_si
    assert audit["curve_error"] < 1e-11
    assert audit["changed_scf_40"] < 1e-4
    assert audit["optical"]["wins"] == {"bare": 3, "kb": 8}
    for row in data["head"]:
        assert max(row["velocity_error"]) < 1e-8
        bare, kb = np.asarray(row["commutator_ha"]).T
        assert bare.min() > 1e-3
        assert kb.max() < 1e-6
        target = row["target_ha2"] / row["local_ha2"]
        assert_allclose(1 + row["nonlocal_ratio"], target, rtol=1e-12)
        assert 0.94 < target < 0.96
        direct = []
        for case in row["cases"]:
            direct.append(case["direct"]["raw_moment_ha2"] / row["target_ha2"])
            lo, hi = case["tail_static_bounds"]
            assert 0 < lo < hi
            assert_allclose(
                case["quadrature"]["static"] - case["direct"]["static"], lo, atol=1e-12
            )
        assert direct[0] < direct[1] < direct[2]
        assert 0.99 < direct[2] < 1.0
    assert {r["direction"] for r in data["batch"]} == set(si_report.TAGS)
    for row in data["batch"]:
        assert row["inverse_residual"] < 1e-10
        assert row["direct_residual"] < 1e-10


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="8³→12³ Si optical R and MAE still change by >5%",
)
def test_si_nonlocal_optical_mesh_stability(archived_si):
    _, audit = archived_si
    assert audit["optical"]["stable"]
