"""Independent arrowhead and radial subspace checks for Ce optical diagnostics."""

import json
from pathlib import Path

import numpy as np
import pytest

from docs.branch_physics import ce_multid as md
from docs.branch_physics import transfer


def _arrowhead():
    f = np.array([[0.15, -0.03, 0.02], [-0.03, 0.33, 0.01], [0.02, 0.01, 1.1]])
    p = np.array([-1.0, -0.8, 0.7, 1.0])
    l = np.array(
        [[0.02, 0.09, -0.06, 0.1], [-0.04, 0.11, -0.05, 0.06], [0.2, 0.06, 0.08, -0.09]]
    )
    return f, p, l


def test_low_dyson_roots_allow_outside_high_orbital():
    f, p, l = _arrowhead()
    big = np.block([[f, l], [l.T, np.diag(p)]])
    e, u = np.linalg.eigh(big)
    keep = np.flatnonzero((e > -0.8) & (e < 0.7))[:2]
    h, c, rep = md._roots(f, p, l, -0.8, 0.7, 2)
    np.testing.assert_allclose(rep["energies_Ha"], e[keep], atol=1e-11, rtol=0)
    np.testing.assert_allclose(
        rep["residue"], np.sum(u[:3, keep] ** 2, axis=0), atol=1e-11, rtol=0
    )
    np.testing.assert_allclose(c.T @ c, np.eye(2), atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.linalg.eigvalsh(h), e[keep], atol=1e-11, rtol=0)
    # Check the actual projected span, independent of signs and normalization.
    np.testing.assert_allclose(c @ c.T @ u[:3, keep], u[:3, keep], atol=1e-11, rtol=0)
    assert np.linalg.norm(h - np.diag(np.diag(h))) > 1e-3
    with pytest.raises(ArithmeticError, match="outside"):
        md._roots(f, p, l, -0.8, 0.7, 3)
    with pytest.raises(ValueError, match="gap"):
        md._roots(f, p, l, -0.9, 0.7, 2)


def test_rotation_and_signed_off_diagonal_covariance():
    f, p, l = _arrowhead()
    r = np.array([[0.6, 0.8, 0], [-0.8, 0.6, 0], [0.0, 0.0, -1]])
    for solve in (
        lambda f, l: md._roots(f, p, l, -0.8, 0.7, 2),
        lambda f, l: md._reduce(f, 2),
    ):
        h, c, _ = solve(f, l)
        y, z, _ = solve(r.T @ f @ r, r.T @ l)
        np.testing.assert_allclose(y, r[:2, :2].T @ h @ r[:2, :2], atol=1e-12, rtol=0)
        np.testing.assert_allclose(z, r.T @ c @ r[:2, :2], atol=1e-12, rtol=0)
    with pytest.raises(ArithmeticError, match="ambiguous"):
        md._reduce(np.diag([0, 1, 1]), 2)
    with pytest.raises(ArithmeticError, match="lost"):
        md._reduce(np.diag([0, 2, 1]), 2)


@pytest.mark.parametrize("outer", [False, True])
def test_coupled_response_by_explicit_auxiliary_hamiltonian(outer, monkeypatch):
    """Doubled singlet + oscillator equations as an independent pole construction."""
    pytest.importorskip("pyscf")
    from pyscf import ao2mo, gto, lib, scf

    with lib.with_omp_threads(1):
        mol = gto.M(atom="O 0 0 0; H .9 .4 .2; H -.6 .7 .1", basis="sto-3g", verbose=0)
        mf = scf.RHF(mol).density_fit().run(conv_tol=1e-13, conv_tol_grad=1e-10)
        monkeypatch.setattr(md, "LOW", 1)
        n = mol.nao
        field = np.random.default_rng(17).normal(size=(2 if outer else 0, n, n))
        field = 0.008 * (field + field.swapaxes(1, 2))
        stiffness = np.array([[1.2, 0.13], [0.13, 1.4]]) if outer else np.zeros((0, 0))
        bath = None
        if outer:
            # The molecule has trivial symmetry. A synthetic polarizable
            # exterior exercises the full vertex with a single irrep.
            packed = lib.pack_tril(field)
            bath = np.linalg.solve(np.linalg.cholesky(stiffness), packed)
            monkeypatch.setattr(
                md.ce_modes,
                "exterior",
                lambda *args: (stiffness, packed, np.zeros(2, int), 0),
            )
            monkeypatch.setattr(
                md.ce_modes, "canonical", lambda x: (x, np.zeros(n, int), 0)
            )
        active = mf.mo_coeff[:, mf.mo_occ == 0]
        actual, stats = md._response(mf, active, bath)
        eri = ao2mo.kernel(mf.with_df.get_eri(), mf.mo_coeff, compact=False).reshape(
            (n,) * 4
        )
        fock = active.T @ mf.get_fock() @ active
        f = mf.mo_coeff.T @ field @ mf.mo_coeff
    assert stats["static_residual_Ha"] < 1e-10
    eps = mf.mo_energy
    rows = np.flatnonzero(mf.mo_occ == 0)
    occ = np.flatnonzero(mf.mo_occ > 0)
    i, a = np.repeat(occ, len(rows)), np.tile(rows, len(occ))
    j, b = i[:, None], a[:, None]
    d = 2 * eri[j, b, i, a]
    aa = np.diag(eps[a] - eps[i]) + d - eri[j, i, b, a]
    bb = d - eri[j, a, b, i]
    q = f[:, i, a]
    zero = np.zeros_like(q)
    z = np.zeros_like(stiffness)
    gen = np.block(
        [
            [aa, bb, -q.T, zero.T],
            [-bb, -aa, q.T, zero.T],
            [zero, zero, z, np.eye(len(q))],
            [-2 * q, -2 * q, stiffness, z],
        ]
    )
    frequency, modes = np.linalg.eig(gen)
    vectors = []
    poles = []
    for w, mode in zip(frequency, modes.T, strict=True):
        if w <= 0:
            continue
        x, y, u, v = np.split(mode, [len(i), 2 * len(i), 2 * len(i) + len(q)])
        norm = np.sqrt(2 * (x @ x - y @ y + u @ v))
        for k, en in enumerate(eps):
            vectors.append(
                (2 * eri[rows, k][:, i, a] @ (x + y) - f[:, rows, k].T @ u) / norm
            )
            poles.append(en - w if mf.mo_occ[k] else en + w)
    for m in [1, 2]:
        j = np.column_stack(vectors)[:m]
        block = np.block([[fock[:m, :m], j], [j.T, np.diag(poles)]])
        energies, states = np.linalg.eigh(block)
        h, c, rep = actual[f"dynamic{m}"]
        keep = np.flatnonzero(
            (energies > rep["gap_Ha"][0]) & (energies < rep["gap_Ha"][1])
        )[0]
        assert h[0, 0] == pytest.approx(energies[keep], abs=1e-11, rel=0)
        p = states[:m, keep]
        assert rep["residue"][0] == pytest.approx(p @ p, abs=1e-11, rel=0)
        assert abs(p @ active[:, :m].T @ mf.get_ovlp() @ c[:, 0]) ** 2 == pytest.approx(
            p @ p, abs=1e-11, rel=0
        )


def test_scalar_ce_channels_and_occupied_overlap():
    pytest.importorskip("pyscf")
    from pyscf import lib

    from docs.branch_physics import ce_environment, ce_joint, ce_oxygen, ce_project

    with lib.with_omp_threads(1):
        g0, _ = ce_environment._reference(ce_environment.molecule(None))
        gas = ce_joint._reference(g0, ce_oxygen.AUX)
        cg, *_ = ce_project.project(gas, gas)
        channels = md._channels(gas, cg)
        f, s = gas.get_fock(), gas.get_ovlp()
        selected = cg.copy()
        for c, e in channels:
            assert c.shape == (len(s), 5)
            np.testing.assert_allclose(f @ c, e * s @ c, atol=1e-8, rtol=0)
            selected, check = md._expand(gas, selected, c)
            assert check["min_norm2"] == pytest.approx(1, abs=1e-10, rel=0)
        assert channels[0][1] < channels[1][1] < 0
        np.testing.assert_allclose(
            selected.T @ s @ selected, np.eye(22), atol=1e-10, rtol=0
        )
        with pytest.raises(ValueError, match="projection loses"):
            md._expand(gas, cg, cg[:, -5:])


@pytest.fixture(scope="module")
def record(tmp_path_factory):
    from scripts.experimental_sources import ce_efg, ce_mg

    path = Path(md.__file__).with_suffix(".json")
    d = json.loads(path.read_bytes())
    db = tmp_path_factory.mktemp("radial") / "data.sqlite"
    assert d["studies"] == {"paterek": ce_efg.build(db), "zapadlik": ce_mg.read(db)}
    return d, md.ce_vertex.score(d["ion"], db)


def test_record_identity_and_frame_tracking(record):
    d, _ = record
    source = d["source"]
    assert source["screened_basis"] == md.ce_oxygen.BASIS[0]
    assert tuple(source["scalar_d_shell_counts"]) == md.RANKS
    assert source["radial_splines"] == d["ion"]["ns"] == 120
    for f in (Path(md.__file__).resolve(), md.BASE.resolve()):
        key = str(f.relative_to(md.BASE.resolve().parents[2]))
        assert source["sha256"][key] == md.ce_structure.sha(f)
    assert d["load_ok"] == (max(d["load"]) < 16)
    assert d["wall_s"] > 0 and d["cpu_with_children_s"] > 0
    spans = d["subspace_overlaps"]
    assert set(spans) == {"dressed", "radial1", "radial2", "radial3"}
    for method, row in spans.items():
        assert tuple(row) == md.ce_oxygen.BASIS[1:]
        for pair in row.values():
            for region in ("host", "ghost"):
                cos2 = pair[region]
                assert len(cos2) == md.LOW
                assert 0 <= min(cos2) <= max(cos2) < 1 + 1e-10
                if method != "dressed" or region == "ghost":
                    assert min(cos2) > 0.5


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="dressed host loses a direction on changing the O basis",
)
def test_historical_host_frame_survives_basis_change(record):
    for pair in record[0]["subspace_overlaps"]["dressed"].values():
        assert min(pair["host"]) > 0.5


def test_references_and_ordered_projected_energies(record):
    d, obs = record
    base = json.loads(md.BASE.read_bytes())
    assert d["check_ion"] == md.ce_speed.check_ion(d["ion"], base["ion"])
    assert tuple(d["results"]) == md.ce_oxygen.BASIS
    for basis, row in d["results"].items():
        assert row["ghost"]["reference"]["electrons"] == 26
        assert row["cluster"]["reference"]["electrons"] == 106
        for part in ["nao", "naux"]:
            assert row["ghost"]["reference"][part] == row["cluster"]["reference"][part]
        ref = base["results"][basis]
        for region, past in [
            ("ghost", ref["ghost"]["reference"]),
            ("cluster", ref["references"]["polarized"]),
        ]:
            current = row[region]["reference"]
            assert current["basis_sha256"] == past["basis_sha256"]
            assert current["energy_Ha"] == pytest.approx(
                past["energy_Ha"], abs=1e-9, rel=0
            )
            assert current["gap_Ha"] > 0 and current["gradient_Ha"] < 1e-6
            spaces = row[region]["spaces"]
            assert len(spaces["radial1"]["levels_Ha"]) == 12
            for k in md.RANKS[1:]:
                first = spaces[f"radial{k - 1}"]
                second = spaces[f"radial{k}"]
                assert second["min_low_norm2"] > 0.5
                # Rayleigh-Ritz ordering applies before the endpoint subtraction.
                assert (
                    np.max(np.subtract(second["levels_Ha"], first["levels_Ha"]))
                    <= 1e-10
                )
        old = base["results"][basis]["bands"]["counterpoise"]
        for name, tol in (("bands_cm1", 1e-6), ("oscillator_strength", 1e-10)):
            np.testing.assert_allclose(
                row["bands"]["dressed"][name], old[name], atol=tol, rtol=0
            )
        for pred in row["bands"].values():
            assert len(pred["bands_cm1"]) == len(pred["oscillator_strength"]) == 5
            assert np.min(pred["oscillator_strength"]) >= 0
            assert pred["min_d_weight"] > 0.5
            recalculated = md.ce_precision.score(pred["bands_cm1"], obs, d["studies"])
            assert recalculated == {k: pred[k] for k in recalculated}


def test_mode_and_pole_closure(record):
    d, _ = record
    svp = d["results"]["def2-svp"]
    for region in ["cluster", "ghost"]:
        r = svp[region]
        a = r["response"]
        assert a["n_ph"] + a["n_bath"] == sum(row["size"] for row in a["modes"])
        assert a["n_poles"] == (a["n_ph"] + a["n_bath"]) * r["reference"]["nao"]
        assert a["static_residual_Ha"] < 1e-10
        for name in ("dynamic12", "dynamic17"):
            p = r["spaces"][name]
            assert max(p["residual_Ha"]) < 1e-12
            assert 0 < min(p["residue"]) <= max(p["residue"]) <= 1
            assert p["min_margin_Ha"] > 0 and p["min_low_norm2"] > 0.5
            np.testing.assert_allclose(
                p["levels_Ha"], p["energies_Ha"], atol=1e-11, rtol=0
            )
    high = svp["cluster"]["spaces"]["dynamic17"]
    assert high["highest_bare_Ha"] > high["gap_Ha"][1]
    assert np.max(high["higher_radial_per_state"]) > 0


@pytest.mark.parametrize(
    "basis,method", [("def2-svp", "dynamic17"), ("def2-qzvp", "radial3")]
)
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="two absolute Ce(III) bands outside the joint 1% target",
)
def test_independent_bands_within_one_percent(record, basis, method):
    panel = record[0]["results"][basis]["bands"][method]
    for sample in [transfer.PRIMARY, transfer.SECOND, "paterek"]:
        assert np.max(np.abs(panel[sample]["relative"])) < 0.01
