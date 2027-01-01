"""Ce IV equal-order radial stress test and fixed cc-pV5Z scalar-host replay.

The 12-orbital increment and length dipole are static. The native radial
signs act as the same diagonal unitary on both, so replaying the 126-grid
energies in the 128-grid gauge must recover every band and strength.
The timings exclude the archived crystal SCF. No extrapolation to a basis
limit or change to the angular and virtual-energy cutoffs is made.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from atomx.constants import HARTREE_CM1
from docs.branch_physics import (
    ce,
    ce_angles,
    ce_batch,
    ce_compensation,
    ce_environment,
    ce_multipole,
    ce_project,
    ce_shells,
    ce_speed,
    ce_structure,
)

ROOT = Path(__file__).resolve().parents[2]
LINES = Path(ce.__file__).with_name("ce_lines.json")


def _identity(folder):
    import pyscf

    s = json.loads(json.dumps(ce_shells.identity(5)))
    if len(s["affinity"]) != 2 or set(s["threads"].values()) != {"1"}:
        raise ValueError("pin two CPUs with serial BLAS")
    files = [Path(__file__), Path(ce_batch.__file__), Path(ce_compensation.__file__)]
    return dict(
        parent=s,
        ns=128,
        ks=9,
        workers=2,
        pyscf=pyscf.__version__,
        sha256={str(f.resolve().relative_to(ROOT)): ce_structure.sha(f) for f in files},
        inputs={k: ce_structure.sha(folder / k) for k in ("shell5.json", "shell5.npz")},
    )


def _audit(ion, n):
    states = ion["states"]
    if not (
        ion["ns"] == n
        and ion["lmax"] == 20
        and ion["cutoff_Ha"] == 3200
        and ion["reference"].startswith(f"CeV:Xe:point:DC:ns={n}:ks=9:")
        and [tuple(x["key"]) for x in states] == list(ce.KEYS)
        and 0 <= ion["core_residual"] < 1e-6
        and 0 <= ion["max_moment_relative_error"] < 1e-10
        and sum(x["poles"] for x in states) == ion["pole_slots"] <= 45_000_000
        and len(ion["ph_dimensions"]) == 23
        and max(ion["ph_dimensions"]) <= 2500
        and all(
            abs(x["residual_Ha"]) < 1e-10 and 0 < x["residue"] <= 1 and x["poles"] > 0
            for x in states
        )
    ):
        raise ValueError("inconsistent Ce IV state, space or residual")
    e = np.array([x["energy_Ha"] for x in states])
    if not np.all(np.diff(e) > 0):
        raise ArithmeticError("changed attachment order")
    return e - e[0]


def _metric(c, s):
    if c.shape != (len(s), 12) or np.iscomplexobj(c):
        raise ValueError("expected real 12-orbital frame")
    r = float(np.linalg.norm(c.T @ s @ c - np.eye(12)))
    if not r < 1e-10:
        raise ArithmeticError("invalid scalar frame metric")
    return r


def _host(row, folder):
    from pyscf import df

    name, aux = ce_shells.SETTINGS[5]
    mol = ce_environment.molecule(ce_angles.geometry("B_dir")[4][:8], oxygen_basis=name)
    fit = df.addons.make_auxmol(mol, row["source"]["auxiliary_basis"])
    key = json.dumps([mol._basis, mol._ecp, fit._basis], sort_keys=True).encode()
    host = row["ground"]["host"]
    if not (
        name == "cc-pv5z"
        and aux == "cc-pv5z-jkfit"
        and mol.nao == host["nao"]
        and fit.nao == host["naux"]
        and hashlib.sha256(key).hexdigest() == host["basis_sha256"]
        and all(row["ground"][k]["gradient_Ha"] < 1e-8 for k in ("host", "ghost"))
        and host["dipole_residual"] < 1e-10
    ):
        raise ValueError("wrong scalar host")
    s = mol.intor_symmetric("int1e_ovlp")
    with np.load(folder / "shell5.npz") as f:
        metric = {k: _metric(f[k], s) for k in ("host", "ghost")}
        c = f["host"]
    with mol.with_common_orig(mol.atom_coord(0)):
        dip = -mol.intor_symmetric("int1e_r", comp=3)
    return c.T @ dip @ c, metric


def _bands(e, field, mu):
    h = field + np.diag(np.repeat(e, [6, 8, 4, 6]))
    if not np.allclose(h, h.T.conj(), atol=1e-11, rtol=0):
        raise ValueError("non-Hermitian increment")
    energy, u = np.linalg.eigh(h)
    d = np.sum(abs(u[14:]) ** 2, axis=0)
    kramers = float(np.max(abs(energy[::2] - energy[1::2])))
    if not (
        kramers < 1e-11
        and d[:14].max() < 0.5 < d[14:].min()
        and np.min(np.diff(energy[::2])) > 1e-11
    ):
        raise ArithmeticError("ambiguous doublets")
    # Sum over final partners and average over the two initial partners.
    amp = u[:, 14:].conj().T @ mu @ u[:, :2]
    omega = energy[14:, None] - energy[None, :2]
    f = (np.sum(abs(amp) ** 2 * omega, axis=0) / 3).reshape(5, 2, 2).sum(axis=(1, 2))
    all_levels = (energy[::2] - energy[0]) * HARTREE_CM1
    return dict(
        bands_cm1=all_levels[7:].tolist(),
        levels_cm1=all_levels.tolist(),
        oscillator_strength=f.tolist(),
        kramers_residual_Ha=kramers,
        spacing_cm1=float(all_levels[8] - all_levels[7]),
    )


def _score(pred, ref):
    a = np.array(pred["bands_cm1"][:2])
    for name in ("yag-xu-2007", "yag-assylbayev-2025", "paterek", "zapadlik"):
        obs = np.array(ref[name]["observed_cm1"])
        pred[name] = dict(
            observed_cm1=obs.tolist(),
            relative=(a / obs - 1).tolist(),
            error_cm1=(a - obs).tolist(),
            spacing_error_cm1=float(np.diff(a - obs)[0]),
        )


def run(folder):
    source = _identity(folder)
    row = json.loads((folder / "shell5.json").read_bytes())
    if row["case"] != 5 or row["source"] != dict(
        source["parent"], affinity=row["source"]["affinity"]
    ):
        raise ValueError("changed host input")
    old = row["ion"]
    ce_speed.check_ion(old, json.loads(ce_shells.BASE.read_bytes())["ion"])
    e0 = _audit(old, 126)
    t, cpu = perf_counter(), sum(os.times()[:4])
    dip, metric = _host(row, folder)
    orbs, bsp, diag, ion = ce_multipole._run(128, 2)
    e = _audit(ion, 128)
    if not np.array_equal(diag, np.repeat(e, [6, 8, 4, 6])):
        raise ValueError("inconsistent spinors")
    field = ce_project.lift(np.array(row["matrix_Ha"]), orbs, bsp)
    mu = np.stack([ce_project.lift(x, orbs, bsp) for x in dip])
    before = _bands(e0, field, mu)
    replay = {}
    for k, tol in (("bands_cm1", 1e-7), ("oscillator_strength", 1e-10)):
        err = float(np.max(abs(np.subtract(before[k], row["bands"][k]))))
        if not err < tol:
            raise ArithmeticError(f"host replay mismatch {k} {err}")
        replay[k] = err
    bands = _bands(e, field, mu)
    _score(bands, row["bands"])
    delta = {
        k: np.subtract(bands[k], before[k]).tolist()
        for k in before
        if k != "kramers_residual_Ha"
    }
    obs = json.loads(LINES.read_bytes())
    levels = np.array(obs["levels_cm1"])
    change = dict(
        levels_cm1=((e - e0) * HARTREE_CM1).tolist(),
        splittings_cm1=np.subtract(
            ion["splittings_cm1"], old["splittings_cm1"]
        ).tolist(),
        line_shifts_cm1={
            k: v["error_cm1"] - old["lines"][k]["error_cm1"]
            for k, v in ion["lines"].items()
        },
        mae_cm1=ion["mae_cm1"] - old["mae_cm1"],
    )
    if source != _identity(folder):
        raise RuntimeError("source or host changed")
    return dict(
        source=source,
        ion=ion,
        ion126_reference=old["reference"],
        nist_order=obs["ordering"],
        nist_levels_cm1=levels.tolist(),
        level_errors_cm1={
            "126": (e0 * HARTREE_CM1 - levels).tolist(),
            "128": (e * HARTREE_CM1 - levels).tolist(),
        },
        ion_delta=change,
        metric_residual=metric,
        replay_errors=replay,
        bands=bands,
        bands126=before,
        crystal_delta=delta,
        wall_excluding_host_scf_s=perf_counter() - t,
        cpu_excluding_host_scf_s=sum(os.times()[:4]) - cpu,
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[2], run(Path(sys.argv[1])))
