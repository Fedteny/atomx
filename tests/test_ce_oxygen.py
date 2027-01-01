"""Test ghost nuclei, AO metric, Fock subtraction and sample identity separately."""

import hashlib
import json
from copy import deepcopy

import numpy as np
import pytest

from atomx.reference_data import spectra
from docs.branch_physics import ce_angles, ce_environment, ce_joint, ce_oxygen, transfer
from scripts import experimental_spectra


def test_only_oxygen_charge_and_electrons_are_removed():
    pytest.importorskip("pyscf")
    from pyscf import lib, scf

    with lib.with_omp_threads(1):
        gas, _ = ce_environment._reference(ce_environment.molecule(None))
        coords = ce_angles.geometry("B_dir")[4][:8]
        mol = ce_environment.molecule(coords, oxygen_basis="sto-3g")
        pair = scf.RHF(mol).density_fit(auxbasis=ce_oxygen.AUX)
        pair.with_df.build()
        with pytest.raises(ValueError, match="matched JKfit"):
            ce_oxygen._ghost(gas, pair)
        atom = ce_joint._reference(gas, ce_oxygen.AUX)
        ghost, audit, dm = ce_oxygen._ghost(atom, pair)
        # Reconstruct the ghost operator from the unembedded all-nuclei
        # Hamiltonian and eight independently evaluated point potentials.
        expected = pair.get_hcore() + 8 * mol.intor("int1e_grids", grids=coords).sum(
            axis=0
        )
        np.testing.assert_allclose(ghost.get_hcore(), expected, rtol=0, atol=1e-11)
        assert audit["electrons"] == 26
        assert np.trace(ghost.get_ovlp() @ dm) == pytest.approx(26, abs=1e-10, rel=0)
        null, _, _, _, _ = ce_oxygen._field(atom, atom)
        np.testing.assert_allclose(null, 0, rtol=0, atol=1e-11)
        field, cg, active, _, _ = ce_oxygen._field(atom, ghost)
        # Compare the spectrum in the transported frame with the original
        # canonical virtual energies. This checks the non-diagonal part too.
        absolute = field + cg.T @ atom.get_fock() @ cg
        weights = active.T @ ghost.get_ovlp() @ ghost.mo_coeff
        expected = ghost.mo_energy[np.sum(weights**2, axis=0) > 0.5]
        np.testing.assert_allclose(
            np.linalg.eigvalsh(absolute), expected, atol=1e-7, rtol=0
        )


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    data = json.loads((ce_oxygen.ROOT / "ce_oxygen.json").read_text())
    for name in ("ce_oxygen.py", "ce_joint.json"):
        path = ce_oxygen.ROOT / name
        assert (
            data["source"]["sha256"]["docs/branch_physics/" + name]
            == hashlib.sha256(path.read_bytes()).hexdigest()
        )
    db = tmp_path_factory.mktemp("oxygen") / "obs.sqlite"
    spectra.create(db, experimental_spectra.records())
    obs = transfer.observations(db)
    for label, line in data["ion"]["lines"].items():
        assert abs(line["theory_cm1"] / obs["asd-ce-3-" + label] - 1) < 0.01
    return data, obs


def test_verify_matched_endpoints_and_geometry(report):
    data, _ = report
    assert (
        ce_oxygen._baseline(data["ion"], data["results"])
        == data["baseline_max_difference"]
    )
    changed = deepcopy(data["results"])
    first = changed[ce_joint.ORBITALS[0]]
    first["bands"]["original"]["bands_cm1"][0] += 1
    with pytest.raises(ArithmeticError, match="endpoint"):
        ce_oxygen._baseline(data["ion"], changed)
    assert data["source"]["geometry_case"] == "B_dir"
    assert list(data["results"]) == list(ce_oxygen.BASIS)
    assert list(data["subspace_overlaps"]) == list(ce_oxygen.BASIS[1:])
    for frames in data["subspace_overlaps"].values():
        assert set(frames) == {"host", "ghost"}
        for values in frames.values():
            assert len(values) == 12
            assert 0 < min(values) <= max(values) <= 1 + 1e-10


@pytest.mark.parametrize("basis", ce_oxygen.BASIS)
def test_fock_partition_and_band_errors(report, basis):
    data, obs = report
    case = data["results"][basis]
    host = case["references"]["polarized"]
    ghost = case["ghost"]["reference"]
    assert (host["electrons"], ghost["electrons"]) == (106, 26)
    for key in ("nao", "naux"):
        assert host[key] == ghost[key]
    for part in ("host", "ghost"):
        assert case[part]["closure_Ha"] < 1e-10
        assert case[part]["hybridization"]["invariant_residual_Ha"] < 1e-6
    g = case["ghost"]
    for name in ("f", "d", "difference"):
        pieces = g["centroids_cm1"]
        assert g["additional_auxiliary_cm1"][name] + g["core_readjustment_cm1"][
            name
        ] == pytest.approx(
            pieces["electrostatic"][name] + pieces["exchange"][name], abs=1e-7, rel=0
        )
        assert case["corrected_cm1"][name] == pytest.approx(
            case["host"]["net_cm1"][name] - g["net_cm1"][name], abs=1e-7, rel=0
        )
    for key in ("original", "counterpoise"):
        pred = case["bands"][key]
        bands = np.array(pred["bands_cm1"][:2])
        for scan in (transfer.PRIMARY, transfer.SECOND):
            measured = np.array([obs[f"{scan}-{i}"] for i in (1, 2)])
            np.testing.assert_allclose(
                pred[scan]["error_cm1"], bands - measured, rtol=0, atol=1e-9
            )
            np.testing.assert_allclose(
                pred[scan]["relative"], bands / measured - 1, rtol=0, atol=1e-12
            )
            assert pred[scan]["spacing_error_cm1"] == pytest.approx(
                (bands[1] - bands[0]) - (measured[1] - measured[0]), abs=1e-9, rel=0
            )


@pytest.mark.parametrize("model", ["original", "counterpoise"])
@pytest.mark.parametrize("scan", [transfer.PRIMARY, transfer.SECOND])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="QZVP absolute Ce:YAG band errors remain above 1%",
)
def test_absolute_bands(report, model, scan):
    row = report[0]["results"]["def2-qzvp"]["bands"][model]
    assert np.max(np.abs(row[scan]["relative"])) < 0.01


def test_exact_transition_partition_is_pair_gauge_invariant():
    # Two coupled Kramers pairs. The off-diagonal alone has zero first-order
    # shift in the old basis, but a nonzero finite contribution.
    eye = np.eye(2)
    old = np.diag([0, 0, 1, 1])
    delta = {"mix": np.kron(np.array([[0, 0.5], [0.5, 0]]), eye), "diagonal": 0.3 * old}
    e, u = np.linalg.eigh(old + sum(delta.values()))
    a, b = np.eye(4)[:, :2], u[:, :2]
    terms, overlap = ce_oxygen._pair_shift(a, b, delta)
    assert terms["mix"] < 0
    assert sum(terms.values()) == pytest.approx(e[0], abs=1e-13)
    p = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2.0)
    q = np.array([[0, 1j], [1, 0]])
    rotated, w = ce_oxygen._pair_shift(a @ p, b @ q, delta)
    assert rotated == pytest.approx(terms, abs=1e-13)
    assert w == pytest.approx(overlap, abs=1e-13)
    with pytest.raises(ValueError, match="unresolved"):
        ce_oxygen._pair_shift(a, np.eye(4)[:, 2:], delta)


def test_exact_band_increment_closure(report):
    data, _ = report
    for b, models in data["increments"].items():
        for arm, inc in models.items():
            low = data["results"][inc["previous"]]["bands"][arm]
            high = data["results"][b]["bands"][arm]
            expected = np.subtract(high["bands_cm1"][:2], low["bands_cm1"][:2])
            assert ("minus_ghost" in inc["terms_cm1"]) == (arm == "counterpoise")
            np.testing.assert_allclose(
                np.sum(list(inc["terms_cm1"].values()), axis=0),
                expected,
                atol=1e-7,
                rtol=0,
            )


@pytest.mark.slow
def test_svp_ghost_against_four_index_jk():
    """Check basis borrowing with both endpoints reoptimized without fitting."""
    pytest.importorskip("pyscf")
    from pyscf import lib, scf

    with lib.with_omp_threads(1):
        site = ce_angles.geometry("B_dir")[4][:8]
        mol = ce_environment.molecule(site, oxygen_basis="def2-svp")
        pair = scf.RHF(mol).density_fit(auxbasis=ce_oxygen.AUX)
        pair.with_df.build()
        base, _ = ce_environment._reference(ce_environment.molecule(None))
        gas = ce_joint._reference(base, ce_oxygen.AUX)
        ghost, _, _ = ce_oxygen._ghost(gas, pair)
        bare, full = (ce_joint._reference(mf, ce_joint.FULL) for mf in (gas, ghost))
        for mf in (bare, full):
            ce_joint._audit(mf, ce_joint.FULL)

        def gap(left, right):
            return ce_oxygen._field(left, right)[3]["net_cm1"]["difference"]

        fitted, direct = gap(gas, ghost), gap(bare, full)
        print("SVP ghost 5d-4f (cm^-1), JKfit and four-index", fitted, direct)
        assert direct < 0 and abs(fitted / direct - 1) < 0.01
