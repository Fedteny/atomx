"""Independent checks on affine embedding, antisites and film observables."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from atomx.properties.transitions import la_radial
from docs.branch_physics import ce_strain as s
from docs.branch_physics import ce_strain_report as report


def rotations():
    return [np.eye(3)] + [2 * np.outer(x, x) - np.eye(3) for x in s.ce_modes._AXES]


def test_strain_cubic_110_and_site_multiplicities():
    shape, meta, _ = s.geometry("free")
    a = meta["cell_A"]
    t = s.SUBSTRATE_A / a - 1
    c, b, g = s.C_GPA
    p = -(c + 3 * b - 2 * g) * t / (c + b + 2 * g)
    expected = set()
    for i, j in combinations(range(3), 2):
        for sign in (-1, 1):
            expected.add(tuple(np.eye(3)[i] + sign * np.eye(3)[j]))
    for v, w in s.NORMALS.values():
        n = np.asarray(v) / np.sqrt(2)
        f = s.clamped(a, v)
        np.testing.assert_allclose(
            f, (1 + t) * np.eye(3) + (p - t) * np.outer(n, n), rtol=0, atol=2e-15
        )
        np.testing.assert_allclose(s.stress(f - np.eye(3)) @ n, 0, atol=1e-10)
        orbit = set()
        for r in rotations():
            u = np.rint(r @ v)
            orbit.add(tuple(u * np.sign(u[np.flatnonzero(u)[0]])))
        assert len(orbit) == w and orbit <= expected
        expected -= orbit
    assert not expected
    assert shape[5].count("O") == 8
    np.testing.assert_array_equal(s.clamped(s.SUBSTRATE_A, [1, 1, 0]), np.eye(3))
    with pytest.raises(ValueError, match="110"):
        s.clamped(a, [1, 1, 1])


def test_sheared_ewald_against_orthogonal_supercell():
    """Use an independent 320-site rectangular construction in rotated axes."""
    shape, meta, _ = s.geometry("mixed")
    a, sites, q, old, new, _ = shape
    f = s.clamped(meta["cell_A"], [1, 1, 0])
    # Cartesian x'=[001], y'=[1,-1,0], z'=[110].
    axes = np.array([[0, 0, 1], [1, -1, 0], [1, 1, 0]]) / np.sqrt([[1], [2], [2]])
    rect = a * np.array([1, np.sqrt(2), np.sqrt(2)]) * np.diag(axes @ f @ axes.T)
    pos = np.vstack([sites, sites + [a, 0, 0]]) @ f.T @ axes.T
    pos = (pos + rect / 2) % rect - rect / 2
    omit = np.vstack([np.zeros(3), old[:8]]) @ f.T @ axes.T
    ref = la_radial.ewald(rect, pos, np.tile(q, 2), omit, *s.ce_environment._EWALD)
    points = np.vstack([np.zeros(3), old[:8], new[:8], [[0.2, -0.37, 0.6]]]) @ f.T
    np.testing.assert_allclose(
        s.lattice(shape, f).at(points), ref.at(points @ axes.T), rtol=0, atol=1e-11
    )
    with pytest.raises(ValueError, match="deformation"):
        s.lattice(shape, np.diag([-1, 1, 1]))


def test_antisites_cover_all_nearest_pairs_without_monopole_changes():
    shape, _, _ = s.geometry("antisite_a")
    xyz = shape[3][8:]
    ids = cdist(xyz, shape[1]).argmin(axis=1)
    distance = cdist(xyz, xyz)
    mask = ((ids >= 24) & (ids < 40))[:, None] & (ids[None, :] < 24)
    pairs = set(
        zip(*np.nonzero(mask & np.isclose(distance, distance[mask].min())), strict=True)
    )
    assert len(pairs) == 8
    for key in ("antisite_a", "antisite_b"):
        case, meta, swap = s.geometry(key)
        c = s.cations(case, swap)
        assert (
            c.count("Al") == 10 and c.count("Y") == 4 and meta["geometry"] == "paterek"
        )
        pair = np.flatnonzero(np.array(c) != case[5][8:])
        assert len(pair) == 2
        for r in rotations():
            mapped = cdist(xyz[pair] @ r, xyz)
            assert mapped.min(axis=1).max() < 1e-10
            pairs.remove(tuple(mapped.argmin(axis=1)))
    assert not pairs
    radial, _, swap = s.geometry("radial")
    assert swap is None
    np.testing.assert_array_equal(radial[4][8:], shape[4][8:])
    np.testing.assert_allclose(
        np.linalg.norm(radial[4][:8], axis=1) * s.ce_host.ANGSTROM,
        np.repeat([2.4165, 2.5], 4),
        atol=1e-12,
        rtol=0,
    )
    with pytest.raises(ValueError, match="unregistered"):
        s.cations(shape, 6)


def test_c1_scalar_against_four_index_contraction():
    pytest.importorskip("pyscf")
    rng = np.random.default_rng(9)
    a = rng.normal(size=(7, 7))
    gram = a @ a.T + np.eye(7)
    q = np.linalg.qr(a)[0][:, :3]
    c = np.linalg.solve(np.linalg.cholesky(gram).T, q)
    dm = 2 * c @ c.T
    m = rng.normal(size=(29, 7, 7))
    m += m.transpose(0, 2, 1)
    eri = np.einsum("pij,pkl->ijkl", m, m)
    v = np.einsum("ijkl,kl->ij", eri, dm) - 0.5 * np.einsum("ikjl,kl->ij", eri, dm)
    i, j = np.tril_indices(7)
    mf = SimpleNamespace(
        get_ovlp=lambda: gram, with_df=SimpleNamespace(_cderi=m[:, i, j])
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        op = s.Full(mf, pool)
        np.testing.assert_allclose(op.scalar(dm, 6), v, atol=1e-11, rtol=0)
        with pytest.raises(ValueError, match="idempotent"):
            op.scalar(dm * 0.9, 6)


def test_film_areas_and_centroids_preserve_absorption_moments():
    rows = {}
    for i, (key, (n, w)) in enumerate(s.NORMALS.items(), 1):
        f = np.array([0.02, 0.002, 0.004, 0.03, 0.01]) * i
        g = f * (i / 3)
        e = np.array([21500, 29000, 49000, 50000, 52000]) + i * 100
        rows[key] = dict(
            structure=dict(normal=list(n), multiplicity=w),
            bands=dict(bands_cm1=e, oscillator_strength=f),
            normal_incidence=g,
            parallel_to_normal=3 * f - 2 * g,
        )
    for t, label in [(False, "oscillator_strength"), (True, "normal_incidence")]:
        merged = report.average(rows, transverse=t)
        area = np.array(merged["oscillator_strength"])
        x = []
        y = []
        for k in ["y", "z"] + ["mixed"] * 4:
            row = rows[k]
            x.append(row["bands"]["bands_cm1"])
            y.append(row[label] if t else row["bands"][label])
        np.testing.assert_allclose(area, np.mean(y, axis=0))
        np.testing.assert_allclose(
            area * merged["bands_cm1"], np.mean(np.multiply(x, y), axis=0)
        )
    with pytest.raises(ValueError, match="three"):
        report.average({"y": rows["y"]})
    rows["mixed"]["parallel_to_normal"][0] = 0
    with pytest.raises(ArithmeticError, match="polarization"):
        report.average(rows)


def test_archived_ensemble_vs_film_and_efg(tmp_path):
    """Rebuild the measured records. Reject extra 'samples' for polarizations."""
    import json

    from docs.branch_physics import ce_weight
    from scripts.experimental_sources import ce_absorbance, ce_efg, ce_film

    data = json.loads((ce_weight.HERE / "ce_strain.json").read_bytes())
    panel = json.loads((ce_weight.HERE / "ce_ionpanel.json").read_bytes())
    database = tmp_path / "ce.sqlite"
    meta, _, _ = ce_absorbance.build(database)
    lab = {"film": ce_film.read(database), "paterek": ce_efg.read(database)}
    assert data["scans"]["film"] == meta["scan_id"]
    assert len(set(data["scans"].values())) == 2
    assert data["film_area"] == {
        k: v["ratio"] for k, v in ce_weight.report(database)["backgrounds"].items()
    }
    refs = {
        r["structure"]["geometry"]: r for r in panel["rows"] if r["index"] in (8, 9)
    }
    rows = data["rows"]
    assert set(rows) == set(s.CASES)
    for key, row in rows.items():
        report.check(row, key, refs[row["structure"]["geometry"]])
        assert row["peak_KiB"] < 18 * 1024**2
        assert row["wall_excluding_gas_s"] > 0 and row["cpu_s"] > 0
        assert row["bands"]["min_d_weight"] > 0.95
        assert row["ground"]["gas"]["gradient_Ha"] < 1e-10
        assert [row["ground"][k]["electrons"] for k in ("host", "gas", "ghost")] == [
            106,
            26,
            26,
        ]
    assert data["free_replay"] == s.ce_survey._delta(
        rows["free"]["bands"], refs["film"]["variants"][0]["bands"]
    )
    sites = {k: rows[k] for k in s.NORMALS}
    bands = {k: r["bands"] for k, r in rows.items()}
    bands.update(
        efg=refs["paterek"]["variants"][0]["bands"],
        coherent=report.average(sites),
        normal_incidence=report.average(sites, transverse=True),
    )
    for key, branch in bands.items():
        result = data["scores"][key]
        sample = result["sample"]
        target = np.array([1e7 / lab[sample][k]["nm"] for k in ("5d1", "5d2")])
        assert data["scans"][sample] == lab[sample]["5d1"]["metadata"]["scan_id"]
        assert result["bands_cm1"] == branch["bands_cm1"][:2]
        assert result["ratio"] == pytest.approx(ce_weight.ratio(branch))
        np.testing.assert_allclose(result["observed_cm1"], target)
        np.testing.assert_allclose(
            result["relative"], np.array(result["bands_cm1"]) / target - 1
        )
        assert result["both_within_one_percent"] == (
            max(map(abs, result["relative"])) <= 0.01
        )
    # This reference model misses the sample shift and second-band strength.
    gap = data["efg_minus_film_cm1"]
    assert gap["observed"][0] == pytest.approx(1e7 / 450 - 1e7 / 458.5)
    assert gap["free"][0] < gap["coherent"][0] < gap["observed"][0]
    assert data["scores"]["free"]["both_within_one_percent"]
    for key in ("coherent", "normal_incidence"):
        assert not data["scores"][key]["both_within_one_percent"]
        assert data["scores"][key]["ratio"] < min(data["film_area"].values())
    ratios = [ce_weight.ratio(bands[k]) for k in ("free", *sites)]
    assert data["isotropic_site_ratio_range"] == [min(ratios), max(ratios)]
    assert (
        max(ratios)
        < data["film_area"]["chord"]
        < data["site_ratios_normal_incidence"]["z"]
    )
    # Wrong site assignment must fail even for a perfectly valid SCF audit.
    with pytest.raises(ValueError, match="structure"):
        report.check(dict(rows["y"], key="z"), "z", refs["film"])


def test_stored_scalar_matrices_reproduce_all_five_doublets():
    """Rebuild energies from the independent radial snapshot and host matrices."""
    import json

    pytest.importorskip("pyscf")
    from atomx.constants import HARTREE_CM1

    data = json.loads((s.ce_outer.HERE / "ce_strain.json").read_bytes())
    ion = json.loads((s.ce_outer.HERE / "ce_outer.json").read_bytes())["gas"]["ion"]
    e = np.repeat([state["energy_Ha"] for state in ion["states"]], [6, 8, 4, 6])
    for row in data["rows"].values():
        assert row["ion_reference"] == ion["reference"]
        h = s.ce_survey._lift(row["matrix_Ha"]) + np.diag(e - e[0])
        w = np.linalg.eigvalsh(h)
        np.testing.assert_allclose(w[::2], w[1::2], atol=1e-11, rtol=0)
        np.testing.assert_allclose(
            (w[14::2] - w[0]) * HARTREE_CM1,
            row["bands"]["bands_cm1"],
            atol=1e-7,
            rtol=0,
        )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="EFG and coherent film do not both meet the two-band one-percent target",
)
def test_paired_one_percent():
    import json

    data = json.loads((s.ce_outer.HERE / "ce_strain.json").read_bytes())
    relative = [data["scores"][k]["relative"] for k in ("efg", "coherent")]
    assert np.max(np.abs(relative)) <= 0.01
