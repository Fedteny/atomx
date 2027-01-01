"""Live differential Ce:YAG checks. Keep the absolute bands and spacing separate."""

import json
from pathlib import Path

import numpy as np
import pytest

from atomx.reference_data import spectra
from docs.branch_physics import ce_bath as bath
from docs.branch_physics import ce_environment as env
from docs.branch_physics import ce_host as host
from docs.branch_physics import ce_project, transfer
from scripts import experimental_spectra

pytest.importorskip("pyscf")
from pyscf import gto, lib, scf


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    with lib.with_omp_threads(1):
        yield


def test_measured_shells_and_exclusion():
    cell, sites, q, old, new, atoms = host.geometry(True)
    np.testing.assert_allclose(
        np.linalg.norm(new, axis=1) * host.ANGSTROM,
        np.repeat([2.40, 2.50, 3.05, 3.41, 3.71], [4, 4, 2, 4, 8]),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(np.cross(old, new), 0, atol=1e-12)
    assert atoms == ["O"] * 8 + ["Al"] * 10 + ["Y"] * 4
    assert np.array_equal(old, host.geometry(False)[4])
    for radius, count in ((0.5, 40), (0.75, 160), (1.0, 404)):
        p = bath._centers(cell, sites, q, old[:8], radius)
        assert len(p) == len(np.unique(p, axis=0)) == count
        assert np.min(np.linalg.norm(p[:, None] - old[:8], axis=2)) > 1
    with pytest.raises(ValueError, match="duplicated"):
        bath._centers(cell, sites, q, new[:8], 0.75)
    with pytest.raises(ValueError, match="14|Al10"):
        host.cation_field(None, atoms[9:], old[9:], new[9:])


def test_cation_monopoles_and_short_range_once():
    """Independently cut the QM block from the joint nuclear + ECP operator."""
    _, _, _, old, new, atoms = host.geometry(True)
    mol = env.molecule(new[:8])
    ions = gto.M(
        atom=list(zip(atoms[8:], new[8:], strict=True)),
        unit="Bohr",
        charge=42,
        basis="lanl2dz",
        ecp=host.CORES,
        verbose=0,
    )
    full = scf.hf.get_hcore(mol + ions)[: mol.nao, : mol.nao]
    # The Ewald term already contains every original +3 point.
    bare = scf.hf.get_hcore(mol) - 3 * mol.intor("int1e_grids", grids=old[8:]).sum(
        axis=0
    )
    correction = host.cation_field(mol, atoms[8:], old[8:], new[8:])
    np.testing.assert_allclose(bare + correction, full, rtol=0, atol=1e-10)


def test_field_and_energy_derivative():
    mol = gto.M(atom="O 0 0 0; H .7 -.4 1.1; H -.5 .8 1", basis="sto-3g", verbose=0)
    p = np.array([[3.0, 2.0, -4.0], [-2.0, -6.0, -2.0]])
    fields = bath._fields(mol, p)
    h = 1e-5
    exact = lib.unpack_tril(fields).reshape(2, 3, mol.nao, mol.nao)
    for k, step in enumerate(h * np.eye(3)):
        numerical = (
            mol.intor("int1e_grids", grids=p + step)
            - mol.intor("int1e_grids", grids=p - step)
        ) / (2 * h)
        np.testing.assert_allclose(exact[:, k], numerical, rtol=0, atol=1e-9)
    # Use the unpacked four-index field and a separate direct inverse.
    a = bath._dipoles(p, 12.0)
    const = bath._sources(p, mol.atom_coords(), mol.atom_charges())
    rng = np.random.default_rng(812)
    dm, delta = rng.normal(size=(2, mol.nao, mol.nao))
    dm += dm.T.copy()
    delta += delta.T.copy()

    def energy(d):
        f = const + np.einsum("pkij,ji->pk", exact, d).ravel()
        return -0.5 * f @ np.linalg.solve(a, f)

    g = -fields.T @ np.linalg.solve(a, const + fields @ bath._pair(dm))
    assert (energy(dm + h * delta) - energy(dm - h * delta)) / (2 * h) == pytest.approx(
        np.sum(lib.unpack_tril(g) * delta), abs=1e-8
    )


def test_polarization_snapshot_and_transport():
    gas, cluster, _ = host.environment(True, True, "6-31g")
    original = dict(cluster.scf_summary)
    geometry = host.geometry(True)
    polarized, operator, report = bath.polarize(cluster, geometry, 0.5)
    assert original == cluster.scf_summary
    assert operator.shape == (120, cluster.mol.nao * (cluster.mol.nao + 1) // 2)
    assert report["polarization_Ha"] < 0
    assert report["gradient_Ha"] < 1e-6 and report["dipole_residual"] < 1e-10
    assert polarized.e_tot == pytest.approx(
        cluster.energy_tot(dm=polarized.make_rdm1()) + report["polarization_Ha"],
        abs=1e-8,
    )
    with pytest.raises(ValueError, match="without"):
        bath.polarize(polarized, geometry, 0.5)
    _, cc, _, _ = ce_project.project(gas, polarized)
    cr, r = host.dress(polarized, cc)
    assert r["min_overlap2"] > 0.5
    rotation = np.linalg.qr(np.random.default_rng(913).normal(size=(12, 12)))[0]
    rotated, _ = host.dress(polarized, cc @ rotation)
    np.testing.assert_allclose(rotated, cr @ rotation, rtol=0, atol=1e-10)
    v = polarized.mo_coeff[:, polarized.mo_occ == 0]
    with pytest.raises(ValueError, match="ambiguous"):
        host.dress(polarized, (v[:, [0]] + v[:, [1]]) / np.sqrt(2))


@pytest.fixture(scope="module")
def joint(tmp_path_factory):
    db = tmp_path_factory.mktemp("host") / "obs.sqlite"
    spectra.create(db, experimental_spectra.records())
    return host.evaluate(db, diagnose=True)


def test_two_predicted_bands_and_gas(joint):
    previous = json.loads(Path(transfer.__file__).with_suffix(".json").read_text())[
        "results"
    ]["gw-50"]
    assert len(joint["lines"]) == 3
    for key, row in joint["lines"].items():
        assert abs(row["relative"]) < 0.01
        assert row["theory_cm1"] == pytest.approx(
            previous["lines"][key]["theory_cm1"], abs=1e-6, rel=0
        )
    mf = joint["routes"]["mean_field"]
    for scan in (transfer.PRIMARY, transfer.SECOND):
        baseline = previous["yag"]["induced"][scan]
        assert np.all(np.abs(mf[scan]["relative"]) < np.abs(baseline["relative"]))
        assert np.max(np.abs(mf[scan]["relative"])) < 0.05
    for route in joint["routes"].values():
        f = np.array(route["oscillator_strength"])
        assert f.shape == (5,) and np.isfinite(f).all() and min(f) > 0
        assert np.all(np.diff(route["bands_cm1"]) > 0)
    assert joint["response"]["cluster"]["n_bath"] == 480
    assert joint["response"]["cluster"]["schur_min"] > 0
    assert joint["response"]["cluster_sensitivity"]["diagnostic_only"]
    assert set(joint["sensitivity_only"]) == {"one_f", "no_transfer"}


@pytest.mark.parametrize("route", ["mean_field", "cohsex"])
@pytest.mark.parametrize("scan", [transfer.PRIMARY, transfer.SECOND])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Two absolute bands are not jointly within 1%",
)
def test_joint_absolute_gate(joint, route, scan):
    assert np.max(np.abs(joint["routes"][route][scan]["relative"])) < 0.01


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Mean-field spacing regresses despite better absolute bands",
)
def test_spacing(joint):
    baseline = json.loads(Path(transfer.__file__).with_suffix(".json").read_text())[
        "results"
    ]["gw-50"]["yag"]["induced"]
    for scan in (transfer.PRIMARY, transfer.SECOND):
        assert abs(joint["routes"]["mean_field"][scan]["spacing_error_cm1"]) < abs(
            baseline[scan]["spacing_error_cm1"]
        )


def test_df_memory_branches_preserve_closed_core():
    """Probe PySCF's in-memory vs. streamed J/K without changing the ion."""
    fields = []
    for budget in (2500, 1):
        mol = env.molecule(None)
        mol.max_memory = budget
        mf, report = env._reference(mol)
        assert report["electrons"] == 26
        fields.append((mf.make_rdm1(), mf.get_fock(), report["energy_Ha"]))
    for before, after in zip(*fields, strict=True):
        np.testing.assert_allclose(before, after, rtol=0, atol=1e-10)
