"""Verify signed spinor observables and compare *paired* exterior models."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from docs.branch_physics import (
    ce,
    ce_environment,
    ce_grid128,
    ce_multipole,
    ce_outer,
    ce_oxygen,
    ce_precision,
    ce_structure,
    ce_survey,
)


def radial(ion):
    poles, dim = ce_multipole.budget(132)
    states = ion["states"]
    e = np.array([s["energy_Ha"] for s in states])
    if not (
        ion["ns"] == 132
        and ion["lmax"] == 20
        and ion["cutoff_Ha"] == 3200
        and ion["reference"].startswith("CeV:Xe:point:DC:ns=132:ks=9:")
        and [tuple(s["key"]) for s in states] == list(ce.KEYS)
        and 0 <= ion["core_residual"] < 1e-6
        and 0 <= ion["max_moment_relative_error"] < 1e-10
        and 0 < sum(s["poles"] for s in states) == ion["pole_slots"] <= poles
        and len(ion["ph_dimensions"]) == 23
        and max(ion["ph_dimensions"]) <= dim
        and all(
            abs(s["residual_Ha"]) < 1e-10 and 0 < s["residue"] <= 1 and s["poles"] > 0
            for s in states
        )
        and np.all(np.diff(e) > 0)
    ):
        raise ValueError("inconsistent 132-spline state or space")
    return e - e[0]


def read(i, folder, source, sha, energies, studies, frames):
    from pyscf import df

    name, basis, specs = ce_outer.model(i)
    shape, meta = ce_outer.structure(name)
    path = folder / f"row{i}.npz"
    row = json.loads((folder / f"row{i}.json").read_bytes())
    actual = row.pop("source")
    row["affinity"] = actual["affinity"]
    if not (
        actual == dict(source, affinity=row["affinity"])
        and row["index"] == i
        and row["basis"] == basis
        and row["auxiliary"] == ce_outer.AUX
        and row["frame_sha256"] == ce_structure.sha(path)
        and row["radial_sha256"] == sha
        and all(row["structure"][k] == v for k, v in meta.items())
        and row["structure"]["site_sha256"]
        == hashlib.sha256(
            np.hstack([shape[1], shape[2][:, None]]).tobytes()
        ).hexdigest()
    ):
        raise ValueError("stale geometry or inputs")
    mol = ce_environment.molecule(shape[4][:8], oxygen_basis=basis)
    fit = df.addons.make_auxmol(mol, {"Ce": ce_oxygen.AUX, "O": ce_outer.AUX})
    key = json.dumps([mol._basis, mol._ecp, fit._basis], sort_keys=True).encode()
    s = mol.intor_symmetric("int1e_ovlp")
    with mol.with_common_orig(mol.atom_coord(0)):
        dip = -mol.intor_symmetric("int1e_r", comp=3)
    with np.load(path) as data:
        for j, (v, (outer, n)) in enumerate(zip(row["variants"], specs, strict=True)):
            gr = v["ground"]
            if not (
                gr["host"]["basis_sha256"] == hashlib.sha256(key).hexdigest()
                and gr["host"]["naux"] == fit.nao
                and gr["host"]["nao"] == mol.nao
                and gr["host"]["dipole_residual"] < 1e-10
                and all(
                    gr[k]["electrons"] == ne
                    and gr[k]["gap_Ha"] > 0
                    and 0 <= gr[k]["gradient_Ha"] < 1e-10
                    for k, ne in [("gas", 26), ("host", 106), ("ghost", 26)]
                )
                and v["outer"]["count"] == n
                and (not n or v["outer"]["basis"] == outer)
            ):
                raise ArithmeticError("inconsistent stationary state or basis")
            coeff = {k: data[f"{j}_{k}"] for k in ("host", "ghost")}
            v["metric"] = {k: ce_grid128._metric(c, s) for k, c in coeff.items()}
            c = coeff["host"]
            field = ce_survey._lift(v["matrix_Ha"])
            mu = ce_survey._lift(c.T @ dip @ c)
            replay = ce_grid128._bands(energies, field, mu)
            b = v["bands"]
            v["replay"] = ce_survey._delta(replay, b)
            v["levels_cm1"] = replay["levels_cm1"]
            for k, score in ce_precision.score(b["bands_cm1"], *studies).items():
                if score != b[k]:
                    raise ValueError("changed measurements")
            u = np.linalg.eigh(field + np.diag(np.repeat(energies, [6, 8, 4, 6])))[1]
            frames[i, j] = mol, coeff, u
    return row


def comparisons(rows, frames):
    pairs = [((i, 0), (i, 1)) for i in range(6)]
    for i in (1, 3):
        pairs.extend([((i, 2), (i, 1)), ((i, 1), (i, 3)), ((i, 1), (i, 4))])
    pairs.append(((1, 1), (1, 5)))
    pairs.extend(
        ((i, j), (k, j))
        for i, k in [(0, 1), (2, 3), (0, 2), (1, 3), (2, 4), (3, 5)]
        for j in range(2)
    )
    pairs.extend(((1, 1), (3, j)) for j in (3, 4))
    pairs.extend(((1, 1), (j, 0)) for j in range(6, len(rows)))
    for a, b in pairs:
        x, y = [rows[i]["variants"][j]["bands"] for i, j in (a, b)]
        delta = {
            k: np.subtract(y[k], x[k]).tolist()
            for k in ("bands_cm1", "oscillator_strength")
        }
        yield dict(left=a, right=b, delta=delta, **ce_survey._overlap(a, b, frames))


def run(db, folder):
    _, ion = ce_outer.restore(folder)
    gas = json.loads((folder / "ion.json").read_bytes())
    e = radial(ion)
    studies = ce_outer.studies(db, ion)
    source = json.loads(json.dumps(ce_outer.fingerprint()))
    source.pop("affinity")
    frames = {}
    rows = [
        read(i, folder, source, gas["sha"], e, studies, frames)
        for i in range(
            len(ce_outer.CASES) + len(ce_outer.TRANSFER) + len(ce_outer.POWDER)
        )
    ]
    path = Path(__file__).resolve()
    source["sha256"][str(path.relative_to(ce_outer.ROOT))] = ce_structure.sha(path)
    return dict(
        source=source,
        gas=gas,
        series=studies[1]["series"],
        rows=rows,
        comparisons=list(comparisons(rows, frames)),
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[3], run(sys.argv[1], Path(sys.argv[2])))
