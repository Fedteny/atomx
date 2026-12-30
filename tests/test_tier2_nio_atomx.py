"""NiO static all-orders data integrity and independent mixed-mesh diagnostics."""

import json

import numpy as np
import pytest
from scipy.io import FortranFile

from scripts import tier2_nio_atomx as ax

HERE = ax.FROZEN.parent / "atomx"


def test_ragged_muffin_tins_trim_fortran_padding(tmp_path):
    """A known spherical charge and distinct boundary offsets on padded grids."""
    (tmp_path / "INFO.OUT").write_text("Convergence targets achieved")
    (tmp_path / "EFERMI.OUT").write_text("0.3")
    (tmp_path / "info.xml").write_text(
        '<info><iter rms="0" deltae="0" chgdst="0" fermidos="0">'
        '<energies fermiEnergy="0.3"/><charges totalcharge="36" core="14" valence="22">'
        '<atom muffin-tin="26"/><atom muffin-tin="6"/></charges></iter></info>'
    )
    meshes = [np.linspace(1e-5, R, n) for R, n in ((2, 350), (1.45, 250))]
    fields = np.full((4, 2, 350, 4), np.nan)
    with FortranFile(tmp_path / "STATE.OUT", "w") as f:

        def ints(*a):
            f.write_record(np.array(a, np.int32))

        for h in (123, 0, 2, 4, 350):
            ints(h)
        for i, r in enumerate(meshes):
            ints(1)
            ints(len(r))
            f.write_record(r)
            rho, coul, xc, v = fields[:, i, : len(r), 0]
            rho[:] = (26, 6)[i] * 3 / (4 * np.pi * (r[-1] ** 3 - r[0] ** 3))
            coul[:] = -(28, 8)[i] / r
            xc[:] = i - 1.0
            v[:] = coul + xc
        ints(2, 2, 2)
        for value in (1, 0, 1, 0, 16):
            ints(value)
        for i, a in enumerate(fields):
            f.write_record(a * np.sqrt(4 * np.pi), np.zeros(10 if i == 3 else 8))
    grids, v, info = ax.fields(tmp_path)
    for i, r in enumerate(meshes):
        np.testing.assert_array_equal(grids[i], r)
        np.testing.assert_allclose(v[i], fields[3, i, : len(r), 0])
    np.testing.assert_allclose(
        info["zero_Ha"], (-15.0 * 4.0 - 8.0 * 1.45) / (4.0 + 1.45**2)
    )


def test_radial_common_energy_origin_and_gauge_invariance():
    z, r, v = np.loadtxt(HERE / "radial.csv", delimiter=",", skiprows=1).T
    np.testing.assert_array_equal(z, np.repeat([28, 8], [350, 250]))
    info = json.loads((HERE / "report.json").read_text())["checks"]
    k, p, *_ = np.loadtxt(HERE / "prediction.csv", delimiter=",", skiprows=1).T
    np.testing.assert_allclose(
        (p**2 - k**2) * ax.BOHR**2 / 2,
        info["ef_Ha"] - info["zero_Ha"],
        rtol=0,
        atol=1e-14,
    )
    for i, species in enumerate((28, 8)):
        mesh, pot = r[z == species], v[z == species]
        assert pot[-1] == info["surface_Ha"][i]

        def solve(shift, mesh=mesh, pot=pot, species=species):
            return ax.phases(
                p[ax.PROBE] * ax.BOHR,
                mesh,
                pot + shift,
                species,
                info["zero_Ha"] + shift,
                2000,
            )[1]

        coarse = solve(0.0)
        # Translating to zero is exact. An arbitrary shift can change V-V0
        # by one ulp, so also compare with subtraction in the same order.
        zero = info["zero_Ha"]
        np.testing.assert_array_equal(coarse, solve(-zero))
        shifted = (pot + 0.75) - (zero + 0.75)
        np.testing.assert_allclose(
            mesh * ((pot - zero) - shifted), 0.0, atol=np.finfo(float).eps
        )
        explicit = ax.phases(p[ax.PROBE] * ax.BOHR, mesh, shifted, species, 0.0, 2000)[
            1
        ]
        np.testing.assert_array_equal(solve(0.75), explicit)
        fine = ax.phases(
            p[ax.PROBE] * ax.BOHR, mesh, pot, species, info["zero_Ha"], 4000
        )[1]
        assert np.max(abs(np.sin(coarse - fine))) == pytest.approx(
            info["phase_checks"][i], abs=1e-10
        )


def test_replay_without_lapw_or_feff(tmp_path):
    report = json.loads((HERE / "report.json").read_text())
    for name in ("radial.csv", "prediction.csv", "input.xml"):
        assert ax.digest(HERE / name) == report["sha256"][name]
    checks = report["checks"]
    assert checks["passed_numerics"] and checks["max_residual"] <= 1e-9
    assert max(np.abs(checks["l14_minus_l12"])) < 0.005
    scores = ax.evaluate(HERE / "prediction.csv")
    assert scores == report["scores"]
    old = json.loads((HERE.parent / "report.json").read_text())
    for window in ("main", "common"):
        assert scores["feff10"][window] == old[window]
    table = np.loadtxt(HERE / "prediction.csv", delimiter=",", skiprows=1)
    table[57, 0] += 0.001
    np.savetxt(tmp_path / "wrong.csv", table, delimiter=",", header="shift")
    with pytest.raises(AssertionError):
        ax.evaluate(tmp_path / "wrong.csv")


@pytest.mark.xfail(
    strict=True,
    reason="Static elastic ground-state NiO fails the frozen 300 K sign and crossing gate",
)
def test_300k_experiment():
    assert ax.evaluate(HERE / "prediction.csv")["full"]["main"]["300"]["passed"]
