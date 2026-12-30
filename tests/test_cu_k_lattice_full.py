"""Checks of the outside-only correction independent of the foil data."""

import json

import numpy as np
import pytest

from docs.spectra_tier2.lattice_full import compare
from scripts import cu_k_lattice_full as full


@pytest.mark.parametrize("shells", [2, 6])
def test_orbit_tables_preserve_equal_length_inequivalent_legs(shells):
    model, _, _ = full.MODELS[shells]
    x = np.array([[0, 0, 0], [3, 3, 0], [4, 1, 1], [-1, 4, 1], [3, 0, -3]])
    v = x[:, None] - x[None]
    tensor, _ = model.covariance(12, v, temps=[11.0, 293.0])
    table = full.orbit_table(x, tensor)
    for i in range(1, len(x)):
        u = x[i] / np.linalg.norm(x[i])
        key = tuple(sorted(abs(x[i])))
        np.testing.assert_allclose(
            table[key], u @ tensor[:, 0, i] @ u, atol=1e-12, rtol=0
        )
    assert abs(table[0, 3, 3] - table[1, 1, 4]).min() > 1e-8
    tensor[0, 0, 3, 0, 0] += 0.001
    with pytest.raises(AssertionError):
        full.orbit_table(x, tensor)


@pytest.mark.parametrize("shells", [2, 6])
def test_only_outside_term_changes(shells):
    _, window, sha = full.MODELS[shells]
    assert full.cu.foil.sha256(window) == sha
    folder = window.parents[2 if shells == 2 else 1] / "lattice_full"
    if shells == 6:
        folder = folder / "six"
    curves, meta = compare.assemble(folder, window)
    report = json.loads((folder / "report.json").read_text())
    assert meta == {
        **report["propagation"],
        "sources": {int(n): v for n, v in report["propagation"]["sources"].items()},
    }
    assert meta["mesh_error"] < 1e-4
    assert np.max(abs(curves["candidate"] - curves["window"])) > 1e-5
    assert not report["passed"]
    assert all(v["high_R"] for k, v in report["checks"].items() if k.isdigit())


@pytest.mark.xfail(
    strict=True,
    reason="Harmonic thermal replacement still degrades the measured cooling difference",
)
@pytest.mark.parametrize("suffix", ["", "six"])
def test_measured_cooling_gate(suffix):
    root = full.lat.D.parent / "lattice_full" / suffix
    scores = json.loads((root / "report.json").read_text())["scores"]["cooling"]
    assert all(
        scores["candidate"][key] <= scores["baseline"][key] for key in ("R", "high_R")
    )
