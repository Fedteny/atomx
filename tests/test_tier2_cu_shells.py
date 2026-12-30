"""Projected Cu calculation, finite radius and phase identity checks."""

import numpy as np
import pytest

from atomx.scattering import real_space as rs
from scripts.cu_k_solid import lattice
from scripts.tier2_cu_reference import feff_input
from scripts.tier2_cu_shells import sites


def test_fixed_atom_counts():
    for r, n in ((6, 79), (7, 135), (8, 177)):
        xyz, _ = sites(r)
        np.testing.assert_array_equal(xyz[0], np.zeros(3))
        assert len(xyz) == n and np.max(np.linalg.norm(xyz, axis=1)) <= r
        coords = feff_input(r).split("ATOMS\n")[1].split("END")[0].splitlines()
        np.testing.assert_allclose(
            np.loadtxt(coords, usecols=(0, 1, 2)), xyz, atol=1e-14, rtol=0
        )
    np.testing.assert_array_equal(sites(6)[0], lattice(10)[0])
    with pytest.raises(ValueError):
        sites(9)


def test_tiled_projection_full_complex_action():
    xyz = sites(6)[0][:13]
    k = np.array([2.7, 4.1])
    d = np.zeros((len(k), len(xyz), 4))
    n = 16 * len(xyz)
    reps, q = rs._cubic_z_basis(xyz, d, rs._lm(3))
    full = rs._propagators(xyz, k, 3, np.arange(n), None, tile_rows=13)
    small = rs._propagators(xyz, k, 3, reps, q, tile_rows=3)
    for a, b in zip(full, small, strict=True):
        np.testing.assert_allclose(a @ q.toarray(), q @ b, atol=2e-12, rtol=1e-11)


def test_budget_before_allocation():
    xyz = np.arange(3 * 180).reshape(180, 3)
    with pytest.raises(ValueError, match="40000"):
        rs.k_edge_chi(xyz, [2], np.zeros((1, len(xyz), 15)), cubic=True)


def test_all_geometrically_possible_orders():
    from scripts.tier2_cu_complete import independent_counts

    assert independent_counts(6) == [78, 732, 1116]
    assert independent_counts(7) == [134, 2364, 13260, 12960]
    assert independent_counts(8) == [176, 5310, 41910, 108960, 42240]


def test_feff_batch_joins_id_and_leg_counts(tmp_path):
    from scripts.tier2_feff_batches import records

    header = b"#_feff.bin v03: FEFF 10.0.0\n#_ 1\n"
    chunks = b"## 1 2 12.0\n$test\n## 2 4 8.0\n$test2\n"
    (tmp_path / "feff.bin").write_bytes(header + chunks)
    lines = b"# path\n----\ntitle\n1 0 99 12 2 2.5\n2 0 10 8 4 5.0\n"
    p = tmp_path / "list.dat"
    p.write_bytes(lines)
    first, blocks, top, rows = records(tmp_path)
    assert first == header and b"".join(blocks) == chunks
    assert top + b"".join(rows) == lines
    for wrong in (b"1 0 10 8 4", b"2 0 10 8 2", b"2 0 10 9 4"):
        p.write_bytes(lines.replace(b"2 0 10 8 4", wrong))
        with pytest.raises(ValueError, match="identity"):
            records(tmp_path)


def test_complete_path_and_temperature_artifacts_agree():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "docs/spectra_tier2/exafs"

    def table(name):
        return np.genfromtxt(root / (name + ".csv"), delimiter=",", names=True)

    curves = table("complete")
    batches = table("batches")
    series = table("six_temperatures")
    d = table("covariance")
    short = table("shells")
    raw = json.loads((root / "complete.json").read_text())
    final = json.loads((root / "batches.json").read_text())
    np.testing.assert_array_equal(
        series["k_inv_A"].reshape(10, -1), np.tile(curves["k_inv_A"], (10, 1))
    )
    warm = series[series["T_K"] == 293]
    for label in ("atomx", "matched"):
        np.testing.assert_allclose(
            warm["chi_" + label], curves["chi_" + label + "_8A"], atol=1e-14, rtol=0
        )
    np.testing.assert_array_equal(warm["chi_feff"], batches["chi_feff_8A"])
    np.testing.assert_allclose(
        short["chi_atomx_8A"] + d["d5"] + d["d6"], d["chi_six"], atol=1e-14, rtol=0
    )
    for radius in ("7", "8"):
        counted = raw["radii"][radius]["reference"]
        np.testing.assert_array_equal(counted["observed"], counted["expected"])
        verified = final["radii"][radius]
        assert verified["max_error"] < 2e-7
        for group in ("parts", "control"):
            parts = verified[group]
            if not parts:
                assert counted["passed"]
                continue
            ids = [i for p in parts for i in range(p["first"], p["first"] + p["count"])]
            assert ids == list(range(1, counted["classes"] + 1))
