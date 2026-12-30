"""Energy and identity contracts for the frozen molecular and atomic XPS gates."""

from types import SimpleNamespace

import numpy as np
import pytest

from atomx.constants import HARTREE_EV
from atomx.types import NuclearModel
from scripts import tier2_xps_core65 as core
from scripts import tier2_xps_ne as neon
from scripts.tier2_xps_basis import uncontract_heavy_s


def test_molecular_binding_sign_and_charge():
    g = dict(n_electrons=10, energy_Ha=-100)
    f = dict(n_electrons=9, energy_Ha=-80)
    assert core.binding(g, f) == pytest.approx(20 * HARTREE_EV)
    with pytest.raises(ValueError, match="one electron"):
        core.binding(g, g)
    with pytest.raises(ValueError, match="binding energy"):
        core.binding(g, dict(f, energy_Ha=-101))


def test_missing_reference_and_max_not_mean(tmp_path):
    changed = tmp_path / "coordinates.txt"
    changed.write_text("1\n# missing reference integrity\nC 0 0 0\n")
    with pytest.raises(ValueError, match="changed"):
        core.geometries(changed)
    rows = {
        name: {"holes": {el: {"binding_eV": e} for el, e in values.items()}}
        for name, values in core.REFERENCES.items()
    }
    rows["methane"]["holes"]["C"]["binding_eV"] += 0.23
    result = core.score(rows)
    assert result["lines"] == 14 and len(rows) == 9
    assert result["mae_eV"] < 0.22 and not result["passed"]
    rows.pop("water")
    with pytest.raises(ValueError, match="incomplete"):
        core.score(rows)


def test_core_target_excludes_larger_unoccupied_tight_s_component():
    # Tightest AO has 0.6 population on an empty MO. The occupied 1s
    # still has unit overlap with the two-dimensional carbon s subspace.
    s, c = np.sqrt(0.4), np.sqrt(0.6)
    mol = SimpleNamespace(
        natm=1,
        atom_symbol=lambda _: "C",
        aoslice_by_atom=lambda: [[0, 2, 0, 2]],
        ao_labels=lambda: ["0 C 1s", "0 C 2s"],
    )
    mf = SimpleNamespace(
        mol=mol,
        mo_coeff=np.array([[s, c], [c, -s]]),
        get_ovlp=lambda: np.eye(2),
        mo_occ=np.array([2.0, 0.0]),
        mo_energy=np.array([-10, 1]),
    )
    idx, label, weight = core.core_index(mf, "C")
    assert idx == 0 and label == "C 1s" and weight == pytest.approx(1)


def test_neon_post_scf_differential_and_double_count_guard():
    g = dict(
        nucleus="point",
        ns=80,
        charge=0,
        energy_Ha=-99.91,
        terms_Ha={"DF": -100, "SE": 0.1, "VP": -0.01, "Breit": 0.0},
    )
    f = dict(
        nucleus="point",
        ns=80,
        charge=1,
        energy_Ha=-69.955,
        terms_Ha={"DF": -70, "SE": 0.05, "VP": -0.005, "Breit": 0.0},
    )
    d = neon.difference(g, f)
    assert d["qed_eV"] == pytest.approx(-0.045 * HARTREE_EV)
    assert d["binding_eV"] == pytest.approx((30 - 0.045) * HARTREE_EV)
    with pytest.raises(ArithmeticError, match="ledger"):
        neon.difference(g, dict(f, energy_Ha=-69.91))
    with pytest.raises(ValueError, match="radial"):
        neon.difference(g, dict(f, ns=120))
    with pytest.raises(ValueError, match="nuclear"):
        neon.difference(g, dict(f, nucleus="fermi"))


def test_live_neon_hole_with_finite_nucleus_and_qed():
    g, f = (neon.state(q, 120, NuclearModel.FERMI) for q in (0, 1))
    d = neon.difference(g, f)
    assert g["occupation"]["1s1/2"] == 2 and f["occupation"]["1s1/2"] == 1
    assert g["nucleus"]["model"] == "fermi"
    assert d["terms_eV"]["SE"] < 0 < d["terms_eV"]["VP"]
    assert d["binding_eV"] == pytest.approx(869.3237791, abs=1e-4)


def test_live_water_restricted_open_shell_core_hole():
    pyscf = pytest.importorskip("pyscf")
    pyscf.lib.num_threads(1)
    # Independent simple geometry, not the SI 002 benchmark coordinates.
    xyz = "O 0 0 0; H 0 0.76 0.58; H 0 -0.76 0.58"
    mf = core.make_scf(xyz, "def2-tzvp", 0)
    mf.kernel()
    g = core.verify(mf, 10)
    f = core.hole(mf, xyz, "def2-tzvp", "O")
    assert 535 < core.binding(g, f) < 545
    assert f["occupation"].count(1) == 1 and f["overlap"] > 0.99
    assert f["energy_Ha"] < f["frozen_energy_Ha"]
    control = core.make_scf(xyz, uncontract_heavy_s(xyz), 0)
    assert control.mol.nao > mf.mol.nao
