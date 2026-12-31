"""Independent recoupling, radial kernel, stage identity and Ar w-line gates."""

import json
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from atomx.constants import HARTREE_EV
from atomx.methods import pair_relativistic as pr
from atomx.physics.csf import matrix
from docs.gw_p0 import ar, ar_freq, ar_perf
from docs.nist_causal import gw_score

pair = pr.pair


@pytest.fixture(scope="module")
def sample():
    r = ar.parent(18, 60)
    v = pair.build(r, lmax=2, radial=7)
    try:
        yield r, v
    finally:
        v.reference.cache.release_shared_banks()


def test_batched_moments_against_independent_radial_columns(sample):
    cache = sample[1].reference.cache
    ws = cache.bsp_data
    rng = np.random.default_rng(81322)
    rho = rng.normal(size=(7, ws["ns"] * ws["ksp"]))
    low, high = pr.trans._ordered(cache, 3)
    assert_allclose(pr._kernel(*low), pr._kernel(*high).T, atol=1e-13, rtol=1e-13)
    for bank in (cache.get_coulomb_factors(3), low, high):
        expected = pair.gw._fields(rho, bank)
        for tile in (None, 1, 7, 60):
            result = pr._apply(bank, pr._kernel(*bank), rho, tile)
            assert_allclose(expected, result, atol=2e-13, rtol=1e-13)


@pytest.mark.parametrize("j", [0, 1])
def test_signed_breit_against_magnetic_substates(sample, j):
    r, v = sample
    f = v.reference
    ws = f.cache.bsp_data
    n = 7
    channels = pair._channels(list(v.spinors), j)
    rows = [
        ((i + 1, a), (k + 1, b))
        for a, b in channels
        for i in range(n)
        for k in range(0 if j else i, n)
    ]
    raw = matrix._breit_radial_evaluator(
        {
            (i + 1, k): (p, q)
            for k, s in v.spinors.items()
            for i, (p, q) in enumerate(s)
        },
        ws,
        r.Z,
        ws["ns"],
    )
    actual = pr._magnetic(f, v.spinors, channels, j, len(rows))
    m = len(rows) // len(channels)
    # Includes equal-orbital factors, exchange of distinct spinors, and
    # the relative sign connecting the two 1s p channels of odd J=1.
    for i, k in ((0, 0), (0, m), (0, 2 * m + 1), (1, m + 2), (2, -1), (-3, -4)):
        independent = ar_freq.coupled_element(*rows[i], *rows[k], j, raw)
        assert abs(independent) > 1e-7
        assert_allclose(actual[i, k], independent, atol=2e-11, rtol=0)


def test_same_basis_ground_and_response(sample):
    r, v = sample
    _, stages = pr.solve(r, nuclear_mass_me=72900.0, lmax=2, radial=7)
    old = v.solve()
    assert_allclose(stages["dc"]["ground"], v.energy, atol=1e-10, rtol=0)
    for key in (
        "omega",
        "strength",
        "primary_weight",
        "primary_strength",
        "fsum",
        "alpha",
    ):
        assert_allclose(stages["dc"][key], old[key], atol=1e-9, rtol=0)
    target = gw_score.observed()[18][0]["eV"]
    errors = []
    for row in stages.values():
        assert row["residual"] < 1e-7
        assert_allclose(row["upper"] - row["ground"], row["omega"], atol=1e-12, rtol=0)
        errors.append(abs(row["omega"][1] * HARTREE_EV - target))
    assert errors[-1] < errors[0]
    assert abs(stages["qed"]["strength"][1] - stages["dc"]["strength"][1]) > 1e-4


def test_reject_nonvanishing_surface_and_double_counting(sample):
    r, _ = sample
    with pytest.raises(ArithmeticError, match="surface"):
        pr._skew(np.eye(2))
    with pytest.raises(ValueError, match="bare"):
        pr.solve(
            replace(
                r,
                calculation_spec=replace(
                    r.calculation_spec, corrections={"breit": True}
                ),
            ),
            nuclear_mass_me=72900,
        )
    with pytest.raises(ValueError, match="mass"):
        pr.solve(r, nuclear_mass_me=0)
    with pytest.raises(MemoryError):
        pr.solve(r, nuclear_mass_me=72900, lmax=25, radial=300)
    with pytest.raises(ValueError, match="explicit"):
        pr.solve(replace(r, Z=2), nuclear_mass_me=7290)


@pytest.fixture(scope="module")
def archive():
    doc = json.loads((ar.HERE / "ar.json").read_bytes())
    assert doc["sources"] == ar.sources()
    assert [tuple(r["mesh"]) for r in doc["cases"]] == ar.JOBS
    return doc["cases"]


def test_archived_pair_space_and_matched_transitions(archive):
    previous = json.loads((ar.HERE.parent / "gw_dyson/pair.json").read_bytes())
    before = {tuple(d["mesh"]): d for d in previous["cases"] if not d["residual_p"]}
    for row in archive:
        job = tuple(row["mesh"])
        assert row["holdout"] == (job[0] in ar.HOLDOUT)
        if not row["holdout"]:
            old = before[job]
            assert row["spinors"] == old["spinors"]
            for q in ("ground", "omega", "strength", "primary_weight", "alpha", "fsum"):
                v = old[q][:4] if isinstance(old[q], list) else old[q]
                assert_allclose(v, row["stages"]["dc"][q], atol=1e-8, rtol=0)
        for stage in row["stages"].values():
            assert stage["residual"] < 1e-7
            assert 0 < min(stage["primary_weight"]) <= max(stage["primary_weight"]) <= 1
            assert stage["fsum"] > sum(stage["strength"]) > 0
            assert_allclose(
                np.subtract(stage["upper"], stage["ground"]),
                stage["omega"],
                atol=1e-12,
                rtol=0,
            )
    # Leave the previously absent three species out of the training-panel gates.
    argon = archive[0]["stages"]
    assert (
        abs(argon["qed"]["omega"][1] * HARTREE_EV - gw_score.observed()[18][0]["eV"])
        < 0.05
    )


def test_frequency_and_timing_archive_identity(archive):
    frozen = archive[0]
    doc = json.loads((ar.HERE / "ar_freq.json").read_bytes())
    assert doc["sources"] == {
        name: ar.xes.digest(ar.xes.ROOT / name) for name in doc["sources"]
    }
    assert [r["nmax"] for r in doc["trials"]] == [2, 3]
    for key, v in doc["base"].items():
        assert_allclose(v, frozen["stages"]["qed"][key], atol=1e-9, rtol=0)
    for row in doc["trials"]:
        assert row["zero_error"] < 1e-8
        change = np.subtract(row["stage"]["omega"], doc["base"]["omega"])
        assert change[0] < 0 < change[1]
        assert row["stage"]["residual"] < 1e-7
        assert min(x["min_projection"] for x in row["details"]) > 0.99
    perf = json.loads((ar.HERE / "ar_perf.json").read_bytes())
    assert perf["sources"] == ar_perf.sources()
    assert [v["tile"] for v in perf["cases"]] == list(ar_perf.ORDER)
    assert ar_perf.check([frozen, *perf["cases"]]) < 1e-9


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Ar 1s2p w model shift remains outside the measured interval",
)
def test_absolute_w(archive):
    observed = gw_score.observed()[18][0]
    assert (
        abs(archive[0]["stages"]["qed"]["omega"][1] * HARTREE_EV - observed["eV"])
        <= observed["unc_eV"]
    )


def test_specific_mass_shift_signed_exchange_against_determinant_ci(sample):
    from atomx.config.csf import enumerate_jj_csfs

    r, v = sample
    orbitals = {
        (1, -1): tuple(v.spinors[-1][0]),
        (2, 1): tuple(v.spinors[1][0]),
        (2, -2): tuple(v.spinors[-2][0]),
    }
    csfs = [c for c in enumerate_jj_csfs("1s1 2p1") if c.total_J2 == 2]
    expected = pr.specific_recoil.momentum_recoil_matrix(
        csfs, orbitals, r._bsp_data, Z=r.Z
    )
    n = len(v.spinors[-1])
    ids = [v.channels.index((-1, c.subshells[1].kappa)) * n * n for c in csfs]
    actual = pr._sms(v.reference, v.spinors, v.channels, 1, len(v.h))
    assert abs(expected[0, 1]) > 1.0
    assert_allclose(actual[np.ix_(ids, ids)], expected, rtol=0, atol=1e-11)


def test_qed_projection_reproduces_signed_hydrogenic_anchors():
    z = 18
    ps = ar.shabaev._projector_set(z)
    orbitals = [(*pq, k) for pq, (_, k) in zip(ps.waves, ps.states, strict=True)]
    actual = ar.qed.get_backend("shabaev").radial_matrix(orbitals, ps.hydrogenic_bsp, z)
    assert ps.qed[0, 1] > 0.01
    assert_allclose(actual, ps.qed, atol=1e-12, rtol=0)


def test_one_body_equal_pair_normalization_and_off_diagonal_signs():
    h = np.array([[2.0, -0.3], [-0.3, -1.0]])
    g = np.array([[1.0, 0.2], [0.2, -2.0]])
    blocks = {-1: h, 1: g}
    v = -0.3 * np.sqrt(2.0)
    assert_allclose(
        pr._one_body(blocks, [(-1, -1)], 0, 3),
        [[4.0, v, 0.0], [v, 1.0, v], [0.0, v, -2.0]],
        rtol=0,
        atol=1e-14,
    )
    assert_allclose(
        pr._one_body(blocks, [(-1, 1)], 1, 4),
        [[3, 0.2, -0.3, 0], [0.2, 0, 0, -0.3], [-0.3, 0, 0, 0.2], [0, -0.3, 0.2, -3]],
        rtol=0,
        atol=1e-14,
    )


def test_frequency_projection_preserves_occupied_reference(sample):
    v = sample[1]
    states, energies, overlaps = ar_freq._basis(v.reference, v.spinors, 2)
    assert set(states) == {(1, -1), (2, -1), (2, 1), (2, -2)}
    assert energies[1, -1] < min(energies[2, k] for k in (-1, 1, -2)) < 0
    assert_allclose(overlaps[1, -1], np.eye(7)[0], rtol=0, atol=1e-10)
    labels, embedding = ar_freq._embed(pair._channels(list(v.spinors), 0), 0, overlaps)
    idx = labels.index(((1, -1), (1, -1)))
    assert_allclose(embedding[:, idx] @ embedding[:, idx], 1.0, rtol=0, atol=1e-10)
