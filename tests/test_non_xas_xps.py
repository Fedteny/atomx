"""Independent checks of the localized core space and the new 16-line trial."""

import json
from pathlib import Path

import numpy as np
import pytest

from docs.non_xas import xps


def archived():
    return json.loads(Path(xps.__file__).with_suffix(".json").read_text())


def test_occupied_rotation_preserves_site_hole_in_nonorthogonal_metric():
    s = np.array([[1.0, 0.21, -0.07], [0.21, 1.0, 0.04], [-0.07, 0.04, 1.0]])
    c = np.linalg.inv(np.linalg.cholesky(s).T)[:, :2]
    # First AO in this metric is a unit vector in the core span.
    ref, weight, _ = xps.localize(c, s, 0, 1)
    v, w, _ = xps.localize(c @ [[0.6, 0.8], [-0.8, 0.6]], s, 0, 1)
    np.testing.assert_allclose([weight, w], 1, rtol=0, atol=1e-13)
    np.testing.assert_allclose(np.outer(ref, ref), np.diag([1, 0, 0]), atol=1e-13)
    np.testing.assert_allclose(np.outer(ref, ref), np.outer(v, v), atol=1e-13)
    # Ambiguity if the selected AO block contains both core orbitals.
    with pytest.raises(ValueError, match="ambiguous"):
        xps.localize(c, s, 0, 2)


def test_s1_pairing_and_signs():
    lines = [
        f"{name} X {key} 100.00 −0.2 100.30 0.10 100.20 0.00 100.20 7 (8,9)"
        for name, keys in xps.SITES.items()
        for key in keys
    ]

    def read(rows):
        return xps.parse(
            "\n".join(["Table S1: Core-level binding energies", *rows, "Table S2:"])
        )

    table = read(lines[::-1])
    assert len(table) == 16
    e, source, _, delta = table["formic acid", "O1s(C=O)"]
    assert e == 100.20 and source == "7 (8,9)" and delta[0] == -0.2
    with pytest.raises(ValueError, match="duplicate"):
        read([*lines, lines[0]])
    with pytest.raises(ValueError, match="incomplete"):
        read(lines[:-1])
    with pytest.raises(AssertionError):
        read([lines[0].replace("−0.2", "0.2"), *lines[1:]])


def test_all_sites_absolute_energies_and_scores():
    data = archived()
    assert not data["failures"]
    records = data["molecules"]
    assert set(records) == set(xps.SITES) and set(records).isdisjoint(
        xps.core.REFERENCES
    )
    items = {
        name: (name, m["cas"], None, m["initial"]["n_electrons"])
        for name, m in records.items()
    }
    xps.validate(records, items)
    errors = []
    for m in records.values():
        for row in m["lines"].values():
            assert all(h["energy_Ha"] < h["frozen_energy_Ha"] for h in row["holes"])
            errors.append(row["binding_eV"] - row["experiment_eV"])
    assert len(errors) == 16 and data["score"]["lower_mae_both"]
    assert np.abs(errors).mean() == pytest.approx(
        data["score"]["methods"]["atomx"]["mae_eV"], abs=1e-12
    )
    assert data["score"]["shifts"]["acetonitrile"]["atomx_eV"] < 0
    records["nitrogen"]["lines"]["N1s"]["holes"].pop()
    with pytest.raises(ValueError, match="missing"):
        xps.validate(records, items)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Ozone middle oxygen is 0.6384 eV above experiment",
)
def test_full_challenge():
    assert archived()["score"]["accuracy_pass"]


def test_live_nitrogen_two_independent_holes():
    pyscf = pytest.importorskip("pyscf")
    pyscf.lib.num_threads(1)
    # Synthetic check, independent of the archived benchmark geometry.
    xyz = "N 0 0 0; N 0 0 1.10"
    ground = xps.scf(xyz, "def2-svp", 0)
    ground.kernel()
    initial = xps.core.verify(ground, 14)
    holes = [xps.hole(ground, xyz, "def2-svp", i) for i in (0, 1)]
    energies = [xps.core.binding(initial, h) for h in holes]
    assert np.ptp(energies) < 1e-5 and 400 < energies[0] < 420
    assert all(h["overlap"] > 0.99 and h["final_weight"] > 0.99 for h in holes)
