import json
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import eigh

from docs.branch_physics import ce_fd as fd


def test_gas_f_complement_and_gauge():
    pytest.importorskip("pyscf")
    from pyscf import lib

    from docs.branch_physics import ce_environment as env

    with lib.with_omp_threads(1):
        gas = fd.ce_joint._reference(
            env._reference(env.molecule(None))[0], fd.ce_oxygen.AUX
        )
        cg = fd.ce_project.project(gas, gas)[0]
        rest, energies = fd.higher_f(gas, cg)
        s = gas.get_ovlp()
        ao = np.flatnonzero(["f" in label[2] for label in gas.mol.ao_labels(fmt=False)])
        assert len(ao) == 21
        all_f = np.column_stack((cg[:, :7], *rest))
        np.testing.assert_allclose(all_f.T @ s @ all_f, np.eye(21), atol=1e-10)
        np.testing.assert_allclose(
            (all_f @ all_f.T @ s)[ao][:, ao], np.eye(21), atol=1e-10
        )
        assert np.all(np.diff(energies) > 0)
        with pytest.raises(ValueError, match="ambiguous"):
            fd.higher_f(gas, np.column_stack((rest[0], cg[:, 7:])))
        ds = [c for c, _ in fd.ce_multid._channels(gas, cg)]
        rot = np.linalg.qr(np.random.default_rng(1337).normal(size=(7, 7)))[0]
        direct = fd.endpoint(gas, gas, ds + rest)[0]
        other = fd.endpoint(gas, gas, ds + [v @ rot for v in rest])[0]
        for k, (h, c, _) in direct.items():
            np.testing.assert_allclose(h, other[k][0], atol=1e-10, rtol=0)
            np.testing.assert_allclose(c, other[k][1], atol=1e-10, rtol=0)
        raw = np.column_stack((cg, *ds, *rest))
        e = eigh(raw.T @ gas.get_fock() @ raw, raw.T @ s @ raw, eigvals_only=True)
        np.testing.assert_allclose(
            np.linalg.eigvalsh(direct["f3d3"][0]), e[:12], atol=1e-10, rtol=0
        )


def test_complete_fd_same_reference_and_channels(tmp_path):
    data = json.loads(Path(fd.__file__).with_suffix(".json").read_bytes())
    old = json.loads(fd.BASE.read_bytes())
    db = tmp_path / "lab.sqlite"
    assert data["studies"] == {
        "paterek": fd.ce_efg.build(db),
        "zapadlik": fd.ce_mg.read(db),
    }
    obs = fd.ce_vertex.score(data["ion"], db)
    assert data["check_ion"] == fd.ce_speed.check_ion(data["ion"], old["ion"])
    for basis in fd.ce_oxygen.BASIS:
        r = data["results"][basis]
        parent = old["results"][basis]
        assert set(r["bands"]) == {"f1d3", "f2d3", "f3d3"}
        for k, tol in (("bands_cm1", 1e-6), ("oscillator_strength", 1e-10)):
            np.testing.assert_allclose(
                r["bands"]["f1d3"][k], parent["bands"]["radial3"][k], atol=tol, rtol=0
            )
        for part in ("cluster", "ghost"):
            end = r[part]
            assert (
                end["reference"]["basis_sha256"]
                == parent[part]["reference"]["basis_sha256"]
            )
            levels = [end["spaces"][f"f{n}d3"]["levels_Ha"] for n in (1, 2, 3)]
            assert np.max(np.diff(levels, axis=0)) < 1e-10
        for pred in r["bands"].values():
            assert min(pred["oscillator_strength"]) >= 0 and pred["min_d_weight"] > 0.5
            score = fd.ce_precision.score(pred["bands_cm1"], obs, data["studies"])
            assert score == {k: pred[k] for k in score}


@pytest.fixture(scope="module")
def refinement():
    from docs.branch_physics import ce_radial_check

    return json.loads(Path(ce_radial_check.__file__).with_suffix(".json").read_bytes())


def test_joint_endpoint_and_gas_evidence(refinement, tmp_path):
    d = refinement
    old = json.loads(fd.BASE.read_bytes())
    parent = json.loads(Path(fd.__file__).with_suffix(".json").read_bytes())
    base = parent["results"]["def2-qzvp"]
    db = tmp_path / "lab.sqlite"
    assert d["studies"] == {
        "paterek": fd.ce_efg.build(db),
        "zapadlik": fd.ce_mg.read(db),
    }
    ion = d["ion"]
    assert ion["ns"] == 126 and ion["lmax"] == 20 and ion["cutoff_Ha"] == 3200
    assert ion["pole_slots"] <= 45_000_000 and max(ion["ph_dimensions"]) <= 2500
    assert (
        ion["max_moment_relative_error"] < 1e-10 and ion["all_lines_within_one_percent"]
    )
    assert ion["mae_cm1"] < old["ion"]["mae_cm1"]
    for x, y in zip(ion["states"], old["ion"]["states"], strict=True):
        assert (
            x["key"] == y["key"]
            and 0 < x["residue"] <= 1
            and abs(x["residual_Ha"]) < 1e-10
        )
    assert d["source"]["oxygen_basis"] == "def2-qzvp"
    for part in ("cluster", "ghost"):
        end = d[part]
        assert (
            end["reference"]["basis_sha256"] == base[part]["reference"]["basis_sha256"]
        )
        assert (
            abs(end["reference"]["energy_Ha"] - base[part]["reference"]["energy_Ha"])
            < 1e-9
        )
        np.testing.assert_allclose(
            end["spaces"]["f3d3"]["levels_Ha"],
            base[part]["spaces"]["f3d3"]["levels_Ha"],
            atol=1e-10,
            rtol=0,
        )
    p = d["bands"]
    assert len(p["oscillator_strength"]) == 5 and min(p["oscillator_strength"]) > 0
    obs = fd.ce_vertex.score(ion, db)
    scores = fd.ce_precision.score(p["bands_cm1"], obs, d["studies"])
    assert scores == {k: p[k] for k in scores}
    for name in scores:
        prior = old["results"]["def2-qzvp"]["bands"]["dressed"][name]
        assert np.all(np.abs(p[name]["relative"]) < np.abs(prior["relative"]))


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="both absolute crystal bands must agree within 1% in each single crystal",
)
def test_single_crystal_all_bands(refinement):
    assert (
        max(
            abs(x)
            for s in ("yag-xu-2007", "yag-assylbayev-2025", "paterek")
            for x in refinement["bands"][s]["relative"]
        )
        < 0.01
    )
