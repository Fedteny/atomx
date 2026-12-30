"""Independent checks of frozen NiO series, path geometry and sign-only gates."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts import tier2_nio_exafs as ni

FOLDER = Path(__file__).resolve().parents[1] / "docs/spectra_tier2/exafs/nio"


def test_read_only_experimental_column_and_grid():
    header = b"# k chi_fit chi_exp (T=XXX \xb1 XX)\n"
    # Invalid fit entries force a failure if they are ever consumed.
    raw = (
        header
        + "".join(f"{i / 20:.14f} forbidden {i}\n" for i in range(1, 401)).encode()
    )
    np.testing.assert_array_equal(ni.read_member(raw), np.arange(66, 181))
    with pytest.raises(ValueError, match="column"):
        ni.read_member(raw.replace(b"chi_exp", b"unknown"))
    with pytest.raises(ValueError, match="grid"):
        ni.read_member(raw.replace(b"3.30000000000000", b"3.30100000000000"))


def test_positive_scaling_and_exact_zeros():
    k = np.arange(1, 9) / 20
    y = np.array([1.0, 0.0, 0.0, -1.0, 1.0, 1.0, 1.0, -1.0])
    pos, direction = ni.crossings(k, y)
    np.testing.assert_allclose(pos, [0.125, 0.225, 0.375])
    np.testing.assert_array_equal(direction, [-1, 1, -1])
    assert ni.score(k, y, 19 * k**3 * y) == ni.score(k, y, y)
    assert ni.score(k, y, -y)["sign_agreement"] == 2 / 8  # both zeros coincide
    assert (
        ni.score(k, y, np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0]))[
            "matched"
        ]
        == 1
    )
    with pytest.raises(ValueError):
        ni.score(k, y, np.full_like(y, np.nan))


def test_geometry_species_and_path_control():
    xyz, t = ni.geometry()
    np.testing.assert_array_equal(np.bincount(t), [1, 54, 38])
    r = np.linalg.norm(xyz, axis=1)
    assert r.max() <= 6
    np.testing.assert_allclose(r[1:7], 2.085)
    np.testing.assert_array_equal(t[1:7], 2)
    np.testing.assert_array_equal(t[7:19], 1)
    assert ni.path_counts() == [80, 786, 1722]
    assert ni.feff_input() == (FOLDER / "feff.inp").read_text()


def test_frozen_scores_without_feff_install():
    report = json.loads((FOLDER / "report.json").read_text())
    path = FOLDER / "frozen.csv"
    assert ni.protocol.sha256(path) == report["sha256"]["frozen.csv"]
    k, chi, *data = np.loadtxt(path, delimiter=",", skiprows=1).T
    np.testing.assert_array_equal(k, ni.GRID)
    for t, raw in zip(ni.TEMPERATURES, data, strict=True):
        for name, i in (("main", 0), ("common", 4)):
            assert ni.score(k[i:], chi[i:], raw[i:]) == report[name][str(t)]
    if ni.ARCHIVE.exists():
        exp, hashes = ni.experiment(ni.ARCHIVE)
        assert hashes == report["member_sha256"]
        np.testing.assert_array_equal(list(exp.values()), data)
