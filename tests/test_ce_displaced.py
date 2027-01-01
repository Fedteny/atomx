"""Checks for displaced neutral-state stationarity, coherent alignment and E1."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_ce_ct_mix import _oracle, _trial
from test_ce_orbital import _args, _fci
from test_ce_orbital import h8 as h8

from atomx.constants import HARTREE_EV
from docs.branch_physics import (
    ce_ct_motion,
    ce_displaced,
    ce_displaced_bath,
    ce_displaced_vib,
    ce_mobile,
    ce_orbital,
)

ROOT = Path(__file__).resolve().parents[1] / "docs/branch_physics"


def test_singlet_overlap_across_frames(h8):
    mf, o, v, _, bath = _args(h8, True)
    rng = np.random.default_rng(382)
    left, right = (_trial(o, v, rng) for _ in range(2))
    ref = _oracle(mf, bath, [left, right])[0][0, 1]
    # Change the ket AO representation, keeping its physical orbitals fixed.
    r = rng.normal(size=(8, 8))
    rot = np.eye(8) + 0.07 * r
    ket = (*(np.linalg.solve(rot, k) for k in right[:2]), right[2])
    cross = mf.get_ovlp() @ rot
    assert ce_displaced.overlap(cross, left, ket) == pytest.approx(ref, abs=1e-12)
    assert ce_displaced.overlap(cross.T, ket, left) == pytest.approx(ref, abs=1e-12)
    negative = ket[0], ket[1], -ket[2]
    assert ce_displaced.overlap(cross, left, negative) == pytest.approx(-ref, abs=1e-12)
    with pytest.raises(ValueError):
        ce_displaced.overlap(cross * 1j, left, ket)


@pytest.mark.parametrize("anchor", [False, True])
def test_displaced_chart_gradient_against_fci(h8, anchor):
    mf, o, v, d, bath = _args(h8, True)
    model = ce_orbital._Chart(mf, o, v, d, bath, 3)
    movable = ce_mobile._Mobile(model, model.initial)
    if not anchor:
        movable = ce_ct_motion._Free(model, movable, movable.start)
    rng = np.random.default_rng(58)
    x = movable.start + rng.normal(size=movable.start.shape) * 0.02
    seed = ce_displaced._state(movable, x)
    env = SimpleNamespace(
        g=model.o,
        s=model.s,
        f=model.f,
        z=model.z,
        position=model.position,
        ref=model.ref,
        v=v,
        exchange=model.reference_exchange,
        bath=bath,
    )
    chart = ce_displaced._Seed(env, seed, anchor).chart(anchor)
    chart.initial = chart.start
    ref = _fci(mf, chart, bath)
    assert ce_displaced.overlap(
        model.s, seed, ce_displaced._state(chart, chart.start)
    ) == pytest.approx(1, abs=1e-11)
    assert chart.value(chart.start)[0] == pytest.approx(movable.value(x)[0], abs=1e-11)
    y = chart.start + rng.normal(size=chart.start.shape) * 0.04
    e, g = chart.value(y)
    value, overlap, mu = ref(y)
    assert e == pytest.approx(value, abs=1e-11)
    assert ce_displaced.overlap(
        model.s, seed, ce_displaced._state(chart, y)
    ) == pytest.approx(overlap, abs=1e-11)
    np.testing.assert_allclose(chart.observe(y)[1], mu, atol=1e-11, rtol=0)
    step = 2e-6
    fd = [(ref(y + h)[0] - ref(y - h)[0]) / (2 * step) for h in np.eye(len(y)) * step]
    np.testing.assert_allclose(g, fd, atol=1e-8, rtol=0)
    bad = seed[0].copy()
    bad[:, 0] *= -1
    with pytest.raises(ValueError, match="graph"):
        ce_displaced._frame(model.s, model.f, model.o, v, (bad, *seed[1:]))


def test_parallel_alignment_is_metric_covariant():
    # Exact model in R^4 with nonorthogonal displaced states.
    h = np.array([[0.1, 0.02], [0.02, 0.2]])
    d = np.array([[0.32, 0.01, 0.11], [-0.02, 0.1, 0.15]])
    angle = np.array([0.11, -0.23])
    cross = np.diag(np.cos(angle))
    r = np.array([[1, 0.72], [-0.03, -1]])
    got = ce_displaced_vib.align(r.T @ r, r.T @ h @ r, r.T @ d, r.T @ cross, np.eye(2))
    for k, expected in (("hamiltonian_Ha", h), ("mu_au", d)):
        np.testing.assert_allclose(got[k], expected, atol=1e-12, rtol=0)
    assert got["minimum_cos2"] == pytest.approx(min(np.cos(angle) ** 2))
    with pytest.raises(ValueError):
        ce_displaced_vib.align(np.eye(2), h, d, 0.5 * cross, np.eye(2))
    with pytest.raises(ArithmeticError, match="interchange"):
        ce_displaced_vib.align(np.eye(2), h, d, cross[:, ::-1], np.eye(2))
    with pytest.raises(ValueError, match="metric"):
        ce_displaced_vib.diagonalize(np.ones((2, 2)), h, d)


def test_linear_dipole_moment_and_interference():
    e = np.array([0.12, 0.25])
    d = np.array([[0.22, 0.31, 0.35], [0.21, 0.10, 0.18]])
    gradient = np.array([[0.4, -0.61, 0.3], [-0.03, 0.22, 0.03]])
    k, mass = 1.0, 400.0
    zero = np.zeros((2, 2))
    s = ce_displaced_vib.sticks(e, d, zero, zero, k, mass, gradient, 12)
    w = np.sqrt(k / mass)
    for i in range(2):
        for j, mu2 in enumerate(
            (np.dot(d[i], d[i]), gradient[i] @ gradient[i] / (2 * mass * w))
        ):
            index = np.argmin(
                abs(np.asarray(s["energy_eV"]) - (e[i] + j * w) * HARTREE_EV)
            )
            assert s["linear_dipole_f"][index] == pytest.approx(
                2 / 3 * (e[i] + j * w) * mu2
            )
    assert np.max(abs(np.array(s["interference_f"]))) < 1e-14
    out = []
    for a in (-1, 1):
        out.append(
            ce_displaced_vib.sticks(
                e,
                d,
                np.array([[-0.1, 0.08], [0.08, 0.05]]),
                np.array([[0.1, 0.04], [0.04, 0.03]]),
                k,
                mass,
                a * gradient,
                32,
            )
        )
    left, right = out
    np.testing.assert_allclose(
        np.subtract(right["linear_dipole_f"], left["linear_dipole_f"]),
        2 * np.asarray(right["interference_f"]),
        atol=1e-12,
        rtol=0,
    )
    assert max(abs(np.array(right["interference_f"]))) > 1e-4
    with pytest.raises(ValueError, match="derivative"):
        ce_displaced_vib.sticks(e, d, zero, zero, k, mass, gradient * 1j, 12)


def test_classical_field_all_projective_extrema():
    # E(theta) = E0 - a² cos²(2 theta)/2. Includes two minima and two
    # distinct saddle directions modulo the physically irrelevant sign.
    s = np.eye(2)
    h = 0.15 * s
    a = 0.12
    q = np.diag([a, -a])[:, :, None]
    states = ce_displaced_bath.stationary(s, h, q)["states"]
    assert [x["energy_eV"] / HARTREE_EV for x in states] == pytest.approx(
        [0.15 - a**2 / 2] * 2 + [0.15] * 2
    )
    assert [x["curvature_Ha"] for x in states] == pytest.approx(
        [4 * a**2] * 2 + [-4 * a**2] * 2
    )
    with pytest.raises(ArithmeticError, match="flat"):
        ce_displaced_bath.stationary(s, h, np.zeros_like(q))


def test_classical_field_covariance_and_residual():
    s = np.array([[1.0, -0.02], [-0.02, 1.0]])
    h = np.array([[0.13, 0.005], [0.005, 0.24]])
    q = np.array([[[0.09, 0.13], [0.04, 0.03]], [[0.04, 0.03], [-0.12, 0.03]]])
    r = np.array([[-1.0, 0.43], [0.05, 0.84]])
    original = ce_displaced_bath.stationary(s, h, q)
    changed = ce_displaced_bath.stationary(
        r.T @ s @ r, r.T @ h @ r, np.einsum("ki,kla,lj->ija", r, q, r)
    )
    assert len(original["states"]) == 2
    for x, y in zip(original["states"], changed["states"], strict=True):
        c = np.array(x["coefficients"])
        assert (c @ s @ r @ y["coefficients"]) ** 2 == pytest.approx(1.0)

        def energy(c):
            c = c / np.sqrt(c @ s @ c)
            field = np.einsum("i,ijk,j->k", c, q, c)
            return c @ h @ c - 0.5 * (field @ field)

        fd = [(energy(c + v) - energy(c - v)) / 2e-6 for v in np.eye(2) * 1e-6]
        assert np.linalg.norm(fd) < 1e-9
        assert x["energy_eV"] == pytest.approx(HARTREE_EV * energy(c), abs=1e-11)
    assert abs(original["gram"][0][1]) > 1e-4


def _archive(name="ce_displaced"):
    return json.loads((ROOT / (name + ".json")).read_bytes())


@pytest.mark.parametrize("tag", [0, 1])
def test_archived_displaced_branches_and_spectrum(tag):
    prior = _archive("ce_ct_transport")["results"][tag]
    r = _archive()["results"][tag]
    center = r["center"]
    assert r["constrained"] == prior["constrained"] == bool(tag)
    np.testing.assert_allclose(
        r["vertical_eV"], prior["vertical_eV"], atol=1e-6, rtol=0
    )
    assert r["mass_me"] == prior["mass_me"]
    rows = [*r["points"], center]
    assert tuple(p["q_bohr"] for p in rows) == ce_displaced.POINTS
    for point in rows:
        assert point["constrained"] == bool(tag)
        g = point["ground"]
        assert (g["electrons"], g["nao"], g["naux"]) == (106, 181, 1166)
        assert g["gradient_Ha"] < 1e-8
        assert point["polarization"]["oxygen_count"] == 162
        assert min(point["frame_min_cos2"]) > 0.99
        assert point["core_boundary_Ha"][0] < -16 < point["core_boundary_Ha"][1]
        assert [a["anchored"] for a in point["endpoints"]] == [True, False]
        for i, a in enumerate(point["endpoints"]):
            assert max(a["orbital_Ha"], a["particle_Ha"]) < 5e-10
            assert a["coefficient_Ha"] < 5e-11
            assert a["core_hole_norm"] < 2e-4 and a["min_seed_overlap"] > 0.99
            assert a["relaxation_eV"] == pytest.approx(
                HARTREE_EV * (a["energy_Ha"] - a["mapped_energy_Ha"]), abs=1e-12
            )
            if point["q_bohr"]:
                assert a["relaxation_eV"] < 0
            else:
                assert abs(a["relaxation_eV"]) < 1e-9
            np.testing.assert_allclose(
                a["dipole_au"], point["mu_au"][i], atol=1e-9, rtol=0
            )
    for mode in ("physical", "transported"):
        v = r[mode]
        assert v["step_converged"] == (max(v["step_relative_error"].values()) < 1e-3)
        for i, step in enumerate((0.01, 0.005)):
            got = ce_displaced_vib.derivatives(
                center, r["points"][2 * i : 2 * i + 2], step, mode
            )
            for key, array in got.items():
                np.testing.assert_allclose(
                    array, v["derivatives"][i][key], atol=1e-9, rtol=0
                )
        s = v["sticks"]
        assert len(s["energy_eV"]) == 512
        assert min(s["total_force_eigenvalues_Ha_bohr2"]) > 0
        # A fresh eigensolve may choose a different electronic phase. Use
        # the stored central dipole in the same basis as both derivatives.
        fine = v["derivatives"][-1]
        test = ce_displaced_vib.sticks(
            np.array(r["vertical_eV"]) / HARTREE_EV,
            np.array(r["dipole_au"]),
            np.array(fine["slope_Ha_bohr"]),
            np.array(fine["hessian_Ha_bohr2"]),
            fine["ground_curvature_Ha_bohr2"],
            r["mass_me"],
            np.array(fine["dipole_derivative"]),
            192,
        )
        for key, tol in (
            ("energy_eV", 1e-8),
            ("condon_f", 1e-10),
            ("linear_dipole_f", 1e-10),
        ):
            np.testing.assert_allclose(test[key][:12], s[key][:12], atol=tol, rtol=0)
        for family in ("condon", "linear_dipole"):
            assert min(s[family + "_f"]) >= 0
            assert sum(s[family + "_f"]) == pytest.approx(
                s[family + "_sum_f"], abs=1e-10
            )
        assert max(abs(np.array(s["interference_f"]))) > 1e-8


@pytest.mark.parametrize("tag", [0, 1])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Optimized CT gap Hessian fails the 1e-3 displacement test",
)
def test_archived_displaced_hessian_gate(tag):
    assert (
        _archive()["results"][tag]["physical"]["step_relative_error"][
            "hessian_Ha_bohr2"
        ]
        < 1e-3
    )


def test_archived_state_specific_field_replay():
    # The archived bath source Gram matrix determines the energy and gradient
    # even though the individual dipoles are not retained.
    rows = [
        point for r in _archive()["results"] for point in (*r["points"], r["center"])
    ]
    bath = _archive("ce_displaced_bath")["results"]
    assert len(rows) == len(bath) == 10
    for i, (d, v) in enumerate(zip(rows, bath, strict=True)):
        assert d["index"] == v["index"] == i
        for k in ("constrained", "q_bohr", "frozen_Ha"):
            assert d[k] == v[k]
        s = np.array(d["metric"])
        h = np.array(d["frozen_Ha"])
        np.testing.assert_allclose(s, v["metric"], atol=1e-10, rtol=0)
        gram = np.array(v["source_gram_Ha"])
        assert np.linalg.eigvalsh(gram)[0] > -1e-10
        assert len(v["states"]) == 2
        x = np.array([a["coefficients"] for a in v["states"]])
        np.testing.assert_allclose(x @ s @ x.T, v["gram"], atol=1e-10, rtol=0)
        assert abs(v["gram"][0][1]) > 1e-2
        for a, z in zip(v["states"], x, strict=True):
            q = (gram @ np.kron(z, z)).reshape(2, 2)
            e = z @ (h - 0.5 * q) @ z
            np.testing.assert_allclose(
                a["energy_eV"], e * HARTREE_EV, atol=1e-10, rtol=0
            )
            f = h - q
            assert np.linalg.norm(f @ z - (z @ f @ z) * s @ z) < 1e-10
            assert a["gradient_Ha"] < 1e-10
        lo, hi = v["states"]
        assert lo["energy_eV"] < min(v["ensemble_eV"][0], *v["endpoint_eV"])
        assert max(v["endpoint_eV"]) < hi["energy_eV"] < v["ensemble_eV"][1]


@pytest.mark.parametrize(
    "tag,mean,sigma", [(0, 0.117607, 0.025912), (1, 0.110037, 0.025495)]
)
def test_first_vibronic_stick_extrapolates_beyond_probes(tag, mean, sigma):
    """Quantify the spatial range of the local quadratic model independently."""
    from scipy.linalg import eigh

    r = _archive()["results"][tag]
    panel = r["physical"]
    d = panel["derivatives"][-1]
    n = 192
    mass = r["mass_me"]
    omega = np.sqrt(d["ground_curvature_Ha_bohr2"] / mass)
    q = np.diag(np.sqrt(np.arange(1, n + 1) / (2 * mass * omega)), 1)
    q = q + q.T
    q2 = (q @ q)[:-1, :-1]
    q = q[:-1, :-1]
    h = np.diag(
        np.add.outer(
            omega * np.arange(n), np.array(r["vertical_eV"]) / HARTREE_EV
        ).ravel()
    )
    h += np.kron(q, d["slope_Ha_bohr"])
    h += np.kron(q2, np.array(d["hessian_Ha_bohr2"]) / 2)
    val, c = eigh(h, subset_by_index=(0, 0))
    assert val[0] * HARTREE_EV == pytest.approx(
        panel["sticks"]["energy_eV"][0], abs=1e-8
    )
    psi = c.reshape(n, 2)
    m = np.vdot(psi, q @ psi)
    std = np.sqrt(np.vdot(psi, q2 @ psi) - m * m)
    assert m == pytest.approx(mean, abs=1e-6)
    assert std == pytest.approx(sigma, abs=1e-6)
    assert m - 3 * std > max(ce_displaced.POINTS)
