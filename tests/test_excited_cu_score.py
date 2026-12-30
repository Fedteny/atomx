"""Protocol checks for the Cu foil EXAFS comparison, independent of FEFF files."""

import json
import zipfile

import numpy as np
import pytest

from scripts import excited_cu_score as cu


def test_k_squared_weighting_and_no_amplitude_fit():
    # A linear χ on the native two-point grid is exact under interpolation.
    k = np.array([3.0, 9.0])
    ref = cu.GRID**2 * (cu.GRID - 5)
    assert cu.GRID.size == 61
    np.testing.assert_allclose(cu.GRID, np.linspace(3, 9, 61), atol=1e-14, rtol=0)
    fit = cu.score(k, 2 * (k - 5), ref)
    assert fit["R"] == pytest.approx(1.0)
    assert fit["pearson_r"] == pytest.approx(1.0)
    assert cu.score(k, -(k - 5), ref)["pearson_r"] == pytest.approx(-1.0)


@pytest.mark.parametrize(
    "k,chi",
    [
        ([3.1, 9.0], [1, 2]),
        ([3, 8.9], [1, 2]),
        ([3, 4, 4, 9], [1, 3, 4, 2]),
        ([3, 9], [np.nan, 2]),
        ([3, 9], [1, 1j]),
        ([3, 9], [0, 0]),
    ],
)
def test_invalid_spectrum(k, chi):
    with pytest.raises(ValueError):
        cu.score(k, chi, cu.GRID)


def test_reference_identity(tmp_path):
    with zipfile.ZipFile(tmp_path / "wrong.zip", "w") as z:
        z.writestr(cu.MEMBER, b"3 1\n9 2\n")
    with pytest.raises(ValueError, match="changed"):
        cu.experiment(tmp_path / "wrong.zip")


def test_feff_geometry():
    atoms = cu.feff_input().split("ATOMS\n")[1].split("END")[0]
    data = np.loadtxt(atoms.splitlines(), usecols=(0, 1, 2, 3))
    assert np.unique(data, axis=0).shape == (13, 4)
    np.testing.assert_array_equal(data[0], 0)
    np.testing.assert_array_equal(data[1:, 3], 1)
    np.testing.assert_allclose(np.linalg.norm(data[1:, :3], axis=1), 3.615 / np.sqrt(2))


def theory_snapshot(factor=1.0):
    k = cu.GRID
    chi = k - 5
    meta = dict(
        model="neutral atomic DF density, local Slater",
        lattice_A=3.615,
        converged=True,
        lmax=[12, 14],
        max_residual=0,
        max_abs_chi_change=0,
        lmax_gate=True,
    )
    return dict(
        k=k,
        single=chi,
        full=factor * chi,
        full_l14=factor * chi,
        residual=np.zeros_like(k),
        residual_l14=np.zeros_like(k),
        positions_A=np.array([(0, 0, 0), *cu.NEIGHBORS]),
        metadata=np.array(json.dumps(meta)),
    )


@pytest.mark.parametrize("field", ["residual", "positions_A", "full_l14"])
def test_inconsistent_snapshot(field):
    data = theory_snapshot()
    data[field][0] += 0.1
    with pytest.raises(ValueError):
        cu.check_theory(data)


@pytest.mark.parametrize(
    "factor, feff, passed", [(1.0, 2, True), (2.0, 2, False), (-1.0, 4, False)]
)
def test_full_only_and_strict_r_factor_gate(
    tmp_path, monkeypatch, factor, feff, passed
):
    k = cu.GRID
    chi = k - 5
    theory = tmp_path / "test.npz"
    np.savez(theory, **theory_snapshot(factor))
    monkeypatch.setattr(cu, "experiment", lambda _: k**2 * chi)
    monkeypatch.setattr(cu, "run_feff", lambda *_: (k, feff * chi, {}))
    assert cu.compare(theory, None, tmp_path, None)["passed"] is passed
