"""A shared two-electron map does not imply a shared one-body field."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from docs.branch_physics import ce_ground, ce_speed, ce_tile, ce_tile_ghost


@pytest.fixture(scope="module")
def evidence():
    return json.loads(Path(ce_tile_ghost.__file__).with_suffix(".json").read_bytes())


def test_matched_reference_energies_and_five_bands(evidence):
    prev = json.loads(ce_tile_ghost.BASE.read_bytes())
    row = evidence["rows"][0]
    assert tuple(r["method"] for r in evidence["rows"]) == ce_tile_ghost.ORDER
    ce_speed.check_ion(evidence["ion"], prev["ion"])
    host = evidence["ground"]["cluster"]
    assert (host["nao"], host["electrons"]) == (309, 106)
    assert host["gradient_Ha"] < 1e-10
    for r in evidence["rows"]:
        gf = r["reference"]
        assert (gf["nao"], gf["naux"], gf["electrons"]) == (309, host["naux"], 26)
        assert gf["gradient_Ha"] < 1e-10 and gf["cycles"] == row["reference"]["cycles"]
        assert (
            len(r["bands"]["oscillator_strength"]) == len(r["bands"]["bands_cm1"]) == 5
        )
        assert abs(gf["energy_Ha"] - row["reference"]["energy_Ha"]) < 1e-10
        for key in ("dm", "hcore", "operator_Ha"):
            assert r["difference"][key] < 1e-10
        for key, tol in (("bands_cm1", 1e-6), ("oscillator_strength", 1e-10)):
            np.testing.assert_allclose(
                r["bands"][key], row["bands"][key], rtol=0, atol=tol
            )
    original = prev["results"][ce_tile_ghost.BASIS]["bands"]
    for k, pred in (("original", evidence["original"]), ("counterpoise", row["bands"])):
        for name in ("bands_cm1", "oscillator_strength"):
            expected = max(abs(np.subtract(pred[name], original[k][name])))
            assert evidence["previous_difference"][k][name] == expected
    for study, score in evidence["scores"].items():
        obs = np.array(original["counterpoise"][study]["observed_cm1"])
        np.testing.assert_allclose(
            score["relative"],
            row["bands"]["bands_cm1"][:2] / obs - 1,
            atol=1e-12,
            rtol=0,
        )


def test_no_changed_density_or_orbital_space(evidence):
    r = evidence["rows"][0]
    a = [np.eye(3)] * 3
    changed = deepcopy(r)
    changed["reference"]["basis_sha256"] = "mismatch"
    with pytest.raises(ArithmeticError, match="changed ghost"):
        ce_tile_ghost.compare(r, changed, a, a)
    b = np.eye(3)
    b[0, 2] = 1.0e-7
    with pytest.raises(ArithmeticError, match="operator_Ha"):
        ce_tile_ghost.compare(r, r, a, [*a[:2], b])


@pytest.mark.slow
def test_live_bare_operator():
    pytest.importorskip("pyscf")
    from pyscf import lib, scf

    with lib.with_omp_threads(1):
        gas, host, bath, _ = ce_tile.solve(oxygen_basis="def2-svp")
        state = host.ce_ground.frame
        before = state.scalar(host.make_rdm1())
        shared, a = ce_tile_ghost.solve(gas, host, method="shared")
        direct, b = ce_tile_ghost.solve(gas, host, method="direct")
        assert a["cycles"] == b["cycles"]
        assert shared.with_df._cderi is host.with_df._cderi
        assert direct.with_df._cderi is not host.with_df._cderi
        np.testing.assert_allclose(
            shared.make_rdm1(), direct.make_rdm1(), atol=1e-10, rtol=0
        )
        np.testing.assert_allclose(
            shared.get_fock(), direct.get_fock(), atol=1e-10, rtol=0
        )
        # Start with the unembedded CeO8 Hamiltonian and remove only the
        # attractive nuclear contributions from O. All AO centers stay put.
        m = host.mol
        expected = scf.hf.get_hcore(m) + 8 * m.intor(
            "int1e_grids", grids=m.atom_coords()[1:]
        ).sum(axis=0)
        np.testing.assert_allclose(shared.get_hcore(), expected, atol=1e-10, rtol=0)
        assert not hasattr(shared, "ce_fixed_bath")
        assert host.ce_ground.bath is bath and host.ce_ground.frame is state
        np.testing.assert_allclose(
            state.scalar(host.make_rdm1()), before, atol=1e-13, rtol=0
        )
        ce_ground._view(host)
        moved = shared.mol.set_geom_(
            shared.mol.atom_coords() + 0.1, unit="bohr", inplace=False
        )
        with pytest.raises(ValueError, match="different ghost"):
            ce_tile_ghost._same_functions(host.mol, moved)
