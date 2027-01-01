"""Controls for periodic image transport, tangent stationarity and C1 exchange."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from docs.branch_physics import ce_defect_relax as geometry
from docs.branch_physics import ce_defect_relax_optics as optics
from docs.branch_physics import ce_defect_relax_report as replay
from docs.branch_physics import ce_defect_relax_valence as valence


def test_image_map_follows_site_not_nearest_after_crossing():
    sites = np.array([[0.0, 0.0, 0.0], [0.15, 0.02, 0.0]])
    new = sites[::-1].copy()
    probes = sites + [[1.0, -1.0, 0.0], [0.0, 1.0, 1.0]]
    images = optics.move(probes, sites, new, 1.0)
    np.testing.assert_allclose(images - probes, new - sites, rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="ambiguous"):
        optics.move(probes, np.vstack([sites, sites]), np.vstack([new, new]), 1.0)
    with pytest.raises(ValueError, match="ambiguous"):
        optics.move(probes + 0.02, sites, new, 1.0)


def test_periodic_antisite_labels_change_species_not_multiplicity():
    c = geometry.inputs("efg")
    swapped = []
    for key in ("antisite_a", "antisite_b"):
        d = geometry.inputs(key)
        assert d["positions_A"] == c["positions_A"]
        assert d["symbols"].count("Y") == 23 and d["symbols"].count("Ce") == 1
        assert d["symbols"].count("Al") == 40 and d["symbols"].count("O") == 96
        i, j = np.flatnonzero(np.array(d["symbols"]) != c["symbols"])
        assert i < 24 <= j < 40
        swapped.append((i, j))
    assert swapped[0] != swapped[1]


def test_sheared_constraint_jacobian_and_projected_virtual_work():
    case = geometry.inputs("mixed")
    s = valence.Cage(case)
    x = np.array(case["positions_A"])
    s.adjust_positions(None, x)
    assert s.audit(x)[0] == pytest.approx(3.0, abs=1e-10)
    rng = np.random.default_rng(91)
    f = rng.standard_normal(x.shape)
    h = 1e-6
    _, jac = s.evaluate(x)
    fd = (s.audit(x + h * f) - s.audit(x - h * f)) / (2 * h)
    np.testing.assert_allclose(fd, jac @ f.ravel(), atol=1e-8, rtol=0)
    tangent, lm = s.project(x, f)
    assert np.linalg.norm(jac @ tangent.ravel()) < 1e-10
    assert np.vdot(f - tangent, tangent) == pytest.approx(0, abs=1e-10)
    np.testing.assert_allclose((f - tangent).ravel(), jac.T @ lm, atol=1e-12)
    y = x.copy()
    y[case["region"][0]] += np.array(case["cell_A"])[1]
    with pytest.raises(ValueError, match="image"):
        s.audit(y)


def test_c1_triangular_pairs_against_full_ordered_eri():
    """Ten exterior sites cross tile 8. Negative cross terms are retained."""
    gto = pytest.importorskip("pyscf.gto")
    q = gto.M(atom="Li 0 0 1; H 0 1 0", basis="sto-3g", verbose=0)
    rng = np.random.default_rng(3)
    o = gto.M(
        atom=[("O", x) for x in rng.normal(size=(10, 3))],
        basis={"O": [[0, [2.0, 1.0]], [1, [0.7, 1.0]]]},
        verbose=0,
    )
    a = rng.normal(size=(o.nao, 9))
    p = a @ a.T
    with ThreadPoolExecutor(max_workers=2) as pool:
        v, _ = optics.triangular(q, o, p, o.atom_coords(), pool)
        with pytest.raises(ValueError, match="symmetric"):
            optics.triangular(q, o, np.tril(p), o.atom_coords(), pool)
    joint = q + o
    # The reference is a dense four-index tensor with no inter-site reductions.
    m = q.nao
    eri = joint.intor("int2e", aosym="s1")
    j = 2 * np.einsum("ijkl,ij->kl", eri[m:, m:, :m, :m], p)
    k = -np.einsum("ijkl,jk->il", eri[:m, m:, m:, :m], p)
    np.testing.assert_allclose(v, [j, k], atol=1e-10, rtol=0)


def test_local_map_strips_rotation_but_retains_nonaffine_distortion():
    x = np.array(list(product((-1.0, 1.0), repeat=3)))
    rotation = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    t = rotation @ np.diag([1.001, 1.0, 0.999])
    residual = np.outer(x[:, 0] * x[:, 1], [0.01, 0.0, 0.0])
    y = x @ t.T + residual
    r = replay.cage_strain(x, y, t)
    np.testing.assert_allclose(r["local_map"], t, atol=1e-12)
    np.testing.assert_allclose(r["principal_strains"], [0.001, 0, -0.001], atol=1e-12)
    assert r["nonaffine_rms_A"] == pytest.approx(0.01)
    with pytest.raises(ValueError, match="singular"):
        replay.cage_strain(np.zeros_like(x), y, t)


def test_archived_forces_bonds_and_periodic_images(tmp_path):
    saved = replay.read(replay.FILE)
    root = tmp_path / "relaxed"
    replay.unpack(root)
    raw, constrained = replay.cells(root)
    assert set(raw) == set(constrained) == set(geometry.CASES)
    for k, v in replay.local_strains(constrained).items():
        for obs in ("principal_strains", "nonaffine_rms_A", "from_macroscopic_rms_A"):
            np.testing.assert_allclose(
                v[obs], saved["local_strains"][k][obs], rtol=0, atol=1e-12
            )
    bound = replay.radial_bound(constrained)
    assert saved["radial_bound"] == bound
    assert bound["reference_valence"] == pytest.approx(3.40051288026)
    limit = bound["valence_three_minimum_mean_A"]
    assert 8 * np.exp((2.114 - limit) / 0.389) == pytest.approx(3.0)
    assert bound["reference_mean_A"] < limit <= min(bound["relaxed_mean_A"].values())
    for key, row in constrained.items():
        case = geometry.inputs(key)
        x = valence.checked(case, row)
        cell = np.array(case["cell_A"])
        xyz = x - x[case["center"]]
        e = optics.embedding(case, row)
        assert e.info["max_force_eV_A"] < 0.01
        assert np.linalg.norm(row["physical_forces_eV_A"], axis=1).max() > 0.01
        assert e.info["Ce_bond_valence"] == pytest.approx(3.0, abs=1e-10)
        assert row["initial_eV"] >= row["final_eV"]
        assert saved["rows"][key]["structure_sha256"] == replay.base.sha(
            root / "ce3/cells" / f"{key}.json"
        )
        assert saved["rows"][key]["structure"]["key"] == key
        np.testing.assert_allclose(
            e.xyz * optics.ce_host.ANGSTROM, xyz[case["region"]], atol=1e-10
        )
        # Enumerate all adjacent Cartesian images independently of the map.
        shifts = np.array(list(product((-1, 0, 1), repeat=3))) @ cell
        images = (xyz[64:] + shifts[:, None, :]).reshape(-1, 3)
        bath = e.bath * optics.ce_host.ANGSTROM
        assert len(bath) == 160 and len(e.frozen) == 32
        ids = cdist(bath, images)
        assert np.all((ids < 1e-9).sum(axis=1) == 1)
        assert np.max((ids < 1e-9).sum(axis=0)) == 1
        assert np.max(cdist(e.frozen, e.bath).min(axis=1)) < 1e-9
        if key in geometry.D2_CASES:
            optics.ce_ground._representative(optics.ce_strain.lattice(e.shape, e.f))
    bad = dict(constrained["mixed"])
    bad["physical_forces_eV_A"] = np.zeros((160, 3)).tolist()
    with pytest.raises(ValueError, match="tangent"):
        valence.checked(geometry.inputs("mixed"), bad)


def test_replay_optical_samples_and_single_acquisition_area(tmp_path):
    from scripts.experimental_sources import ce_absorbance

    data = replay.read(replay.FILE)
    db = tmp_path / "film.sqlite"
    ce_absorbance.build(db)
    original = replay.read(replay.HERE / "ce_strain.json")
    old = replay.read(replay.HERE / "ce_ionpanel.json")
    refs = {r["structure"]["geometry"]: r for r in old["rows"] if r["index"] in (8, 9)}
    ion = replay.read(replay.HERE / "ce_outer.json")["gas"]["ion"]
    for spectra, cells in (("rows", "constrained"), ("controls", "raw")):
        for key, row in data[spectra].items():
            ref = refs[row["structure"]["geometry"]]
            replay.check_optics(row, key, data[cells][key], ref)
            assert (
                row["peak_KiB"] < 15 * 1024**2
                and row["wall_excluding_structure_and_gas_s"] > 0
            )
    levels = replay.ce_outer.studies(db, ion)
    area = replay.ce_weight.report(db)
    assert levels[1]["film"]["5d1"]["metadata"]["scan_id"] == area["scan_id"]
    result = replay.score(data["rows"], data["controls"], original, levels, area)
    assert result == {k: data[k] for k in result}
    assert result["efg_minus_film_cm1"]["observed"][0] == pytest.approx(
        1e7 / 450 - 1e7 / 458.5
    )
    assert set(data["controls"]) == set(replay.CONTROLS)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Actual relaxed ensemble still exceeds the joint band target",
)
def test_joint_accuracy():
    rows = replay.read(replay.FILE)["scores"]
    assert np.max(np.abs([rows[k]["relative"] for k in ("efg", "coherent")])) <= 0.01
