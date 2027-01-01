"""Independent signed pole and two-leg checks for the embedded Ce panel."""

import json
from pathlib import Path

import numpy as np
import pytest

from docs.branch_physics import ce_screen_vertex as sv


def test_signed_unreduced_generalized_star_and_gauge():
    from scipy.linalg import block_diag, eig, polar

    f = np.array([[-0.21, 0.023, -0.021], [0.023, 0.12, 0.061], [-0.021, 0.061, 1.09]])
    p = np.array([-1.2, -0.74, 0.91, 1.73])
    a = np.array(
        [
            [0.11, -0.19, 0.16, 0.09],
            [0.08, 0.17, 0.16, -0.11],
            [-0.12, 0.099, -0.15, 0.132],
        ]
    )
    b = a + np.array(
        [
            [0.07, -0.02, 0.01, 0.05],
            [-0.025, 0.058, 0.04, -0.012],
            [0.08, -0.04, 0.02, 0.052],
        ]
    )
    d = np.diag(p)
    z = np.zeros_like(d)
    # Cross metric couples auxiliary blocks on the left and right.
    u, v = a / np.sqrt(2.0), b / np.sqrt(2.0)
    h = np.block([[f, u, v], [u.T, z, d], [v.T, d, z]])
    metric = block_diag(np.eye(3), np.block([[z, np.eye(4)], [np.eye(4), z]]))
    energies, states = eig(h, metric)
    select = np.flatnonzero((energies.real > -0.5) & (energies.real < 0.7))
    assert len(select) == 2 and np.max(abs(energies[select].imag)) < 1e-13
    select = select[np.argsort(energies[select].real)]
    energies = energies[select].real
    vec = states[:, select].real
    weight = np.linalg.norm(vec[:3], axis=0) ** 2 / np.diag(vec.T @ metric @ vec)
    x = vec[:3] / np.linalg.norm(vec[:3], axis=0)
    orth, _ = polar(x)
    rotation, _ = polar(orth[:2].T)
    expected = rotation.T @ np.diag(energies) @ rotation
    assert np.ptp(weight) > 0.001 and abs(expected[0, 1]) > 0.001
    for w in (np.eye(3), np.array([[0.8, 0.6, 0], [-0.6, 0.8, 0], [0, 0, -1]])):
        h, frame, r = sv._signed_low(
            w.T @ f @ w, p, w.T @ a, w.T @ (b - a), -0.7, 0.88, 2
        )
        q = w[:2, :2]
        np.testing.assert_allclose(h, q.T @ expected @ q, atol=2e-12, rtol=0)
        np.testing.assert_allclose(frame, w.T @ orth @ rotation @ q, atol=2e-12, rtol=0)
        np.testing.assert_allclose(r["residue"], weight, atol=2e-12, rtol=0)
        assert 0 < r["central_metric_lower_bound"] < 1
        assert r["augmented_metric_error"] < 1e-11


def test_indefinite_weight_and_boundary_rejection():
    f = np.zeros((1, 1))
    p = np.array([-1.0, 1.0])
    a = np.ones((1, 2))
    with pytest.raises(ArithmeticError, match="nonpositive"):
        sv._signed_low(f, p, a, -2 * a, -1, 1, 1)
    with pytest.raises(ArithmeticError, match="exceeds unity"):
        sv._signed_low(f, p, a, -1.1 * a, -1, 1, 1)
    with pytest.raises(ArithmeticError, match="uncertified"):
        sv._signed_low(f, p, a, 2 * a, -1, 1, 1)
    with pytest.raises(ValueError, match="pole"):
        sv._signed_low(f, p, a, a, -2, 1, 1)
    with pytest.raises(ArithmeticError, match="unresolved"):
        sv._signed_low(np.eye(2) * 0.1, p, np.zeros((2, 2)), np.zeros((2, 2)), -1, 1, 1)


@pytest.mark.parametrize("outer", [False, True])
def test_signed_vertex_full_space_water(monkeypatch, outer):
    pytest.importorskip("pyscf")
    from pyscf import gto, lib, scf

    with lib.with_omp_threads(1):
        mol = gto.M(atom="O 0 0 0; H .9 .4 .2; H -.6 .7 .1", basis="sto-3g", verbose=0)
        mf = scf.RHF(mol).density_fit().run(conv_tol=1e-13, conv_tol_grad=1e-10)
        active = mf.mo_coeff[:, mf.mo_occ == 0]
        n = mol.nao
        if outer:
            field = np.random.default_rng(17).normal(size=(2, n, n))
            packed = lib.pack_tril(0.008 * (field + field.swapaxes(1, 2)))
            stiff = np.array([[1.2, 0.13], [0.13, 1.4]])
            bath = np.linalg.solve(np.linalg.cholesky(stiff), packed)
            monkeypatch.setattr(
                sv.ce_modes,
                "exterior",
                lambda *args: (stiff, packed, np.zeros(2, int), 0.0),
            )
            monkeypatch.setattr(
                sv.ce_modes, "canonical", lambda x: (x, np.zeros(n, int), 0.0)
            )
        else:
            bath = None
        rot = np.array([[0.8, -0.6], [0.6, 0.8]])
        (poles, l, k, lo, hi), report = sv._poles(mf, active @ rot, bath)
        eps = mf.mo_energy[mf.mo_occ == 0]
        h, _, metrics = sv._signed_low(
            rot.T @ np.diag(eps) @ rot, poles, l, k, lo, hi, 2
        )
        # The older invariant-space solver packs symmetric pair products
        # and uses an independent root/metric solver in the eigenbasis.
        *_, legacy = sv.ce_gamma.terms(mf, active, bath=bath, dyson=True)
        np.testing.assert_allclose(
            rot @ h @ rot.T - np.diag(eps), legacy["dyson_Ha"], atol=3e-12, rtol=0
        )
        np.testing.assert_allclose(
            metrics["residue"],
            legacy["dyson"][0]["quasiparticle_weight"],
            atol=2e-12,
            rtol=0,
        )
        assert report["n_poles"] == n * (10 + 2 * outer)
        assert report["static_residual_Ha"] < 1e-11


@pytest.fixture(scope="module")
def record(tmp_path_factory):
    db = tmp_path_factory.mktemp("screen") / "lab.sqlite"
    data = json.loads(Path(sv.__file__).with_suffix(".json").read_bytes())
    studies = {"paterek": sv.ce_efg.build(db), "zapadlik": sv.ce_mg.read(db)}
    assert studies == data["studies"]
    obs = sv.ce_vertex.score(data["ion"], db)
    return data, obs


def test_registered_matched_subtraction_and_spinors(record):
    d, obs = record
    old = json.loads(sv.BASE.read_bytes())
    base = old["results"][sv.BASIS]
    fd = json.loads(sv.FULL.read_bytes())["results"][sv.BASIS]
    assert sv.ce_speed.check_ion(d["ion"], old["ion"]) == d["check_ion"]
    assert d["wall_s"] > d["through_ground_and_gw_s"] > 0
    assert d["load_ok"] == (max(d["load"]) < 16)
    assert d["source"]["oxygen_basis"] == d["source"]["screened_basis"] == sv.BASIS
    for path in (sv.BASE, sv.FULL, Path(sv.__file__).resolve()):
        assert d["source"]["sha256"][
            str(path.relative_to(sv.BASE.parents[2]))
        ] == sv.ce_structure.sha(path)
    for part, ne in (("cluster", 106), ("ghost", 26)):
        r = d[part]["reference"]
        assert r["electrons"] == ne
        for ctrl in (base, fd):
            assert r["basis_sha256"] == ctrl[part]["reference"]["basis_sha256"]
            assert abs(r["energy_Ha"] - ctrl[part]["reference"]["energy_Ha"]) < 1e-9
    for name, reference in (
        ("static12", base["bands"]["dressed"]),
        ("dynamic12", base["bands"]["dynamic12"]),
        ("dynamic17", base["bands"]["dynamic17"]),
        ("static36", fd["bands"]["f3d3"]),
    ):
        for k, tol in (("bands_cm1", 1e-6), ("oscillator_strength", 1e-10)):
            np.testing.assert_allclose(
                d["bands"][name][k], reference[k], atol=tol, rtol=0
            )
    for y in d["bands"].values():
        assert y["min_d_weight"] > 0.5 and y["max_ground_d_weight"] < 0.5
        assert len(y["bands_cm1"]) == len(y["oscillator_strength"]) == 5
        assert min(y["oscillator_strength"]) >= 0
        scores = sv.ce_precision.score(y["bands_cm1"], obs, d["studies"])
        assert scores == {k: y[k] for k in scores}


def test_real_signed_metric_and_pole_accounting(record):
    d, _ = record
    for part, ph, bath in (("cluster", 6360, 480), ("ghost", 2080, 0)):
        end = d[part]
        for n in (17, 36):
            m = end["modes"][str(n)]
            assert (m["n_ph"], m["n_bath"]) == (ph, bath)
            assert m["n_poles"] == 173 * (ph + bath)
            assert sum(x["count"] for x in m["blocks"]) == ph + bath
            assert m["static_residual_Ha"] < 1e-10
            assert max(x["residual"] for x in m["blocks"]) < 1e-8
            assert m["max_offblock_norm"] < 1e-9
        for n in (12, 17, 36):
            a = end["spaces"][f"vertex{n}"]
            assert a["negative_factor_trace_Ha2"] > 0
            assert 0 < a["central_metric_lower_bound"] <= 1
            assert a["augmented_metric_error"] < 1e-8
            assert a["min_low_norm2"] > 0.5 and a["min_margin_Ha"] > 0
            assert len(a["energies_Ha"]) == len(a["residue"]) == 12
            assert np.all(np.diff(a["energies_Ha"]) >= -1e-11)
            assert max(a["residual_Ha"]) < 1e-12
            assert 0 < min(a["residue"]) <= max(a["residue"]) <= 1 + 1e-10
            assert a["gap_Ha"] == end["spaces"][f"dynamic{n}"]["gap_Ha"]
            assert (
                max(
                    abs(
                        np.subtract(
                            a["levels_Ha"], end["spaces"][f"dynamic{n}"]["levels_Ha"]
                        )
                    )
                )
                > 1e-5
            )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="the one-sided dynamical vertex remains blue",
)
def test_vertex_crystal_positions(record):
    y = record[0]["bands"]["vertex36"]
    assert (
        max(
            abs(v)
            for key in ("yag-xu-2007", "yag-assylbayev-2025", "paterek")
            for v in y[key]["relative"]
        )
        < 0.01
    )
