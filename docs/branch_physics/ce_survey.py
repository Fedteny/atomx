"""Cross radial and ligand controls without splicing transitions or fitting peaks.

The native spinor phases cancel when *both* the field and every component
of the length dipole use the same basis. Replay all five strengths and
frequencies at the original radial order before changing the gas energies.
Only the static scalar increments admit this replay.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag

from docs.branch_physics import (
    ce_angles,
    ce_diffuse,
    ce_environment,
    ce_grid128,
    ce_precision,
    ce_shells,
    ce_speed,
    ce_structure,
    ce_vertex,
    transfer,
)
from scripts.experimental_sources import ce_efg, ce_film, ce_mg

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FILES = ("shells", "diffuse", "grid128", "screen_vertex", "spin_screen")
BULK = (transfer.PRIMARY, transfer.SECOND, "paterek")
PAIRS = (
    (0, 1),
    (1, 2),
    (1, 7),
    (2, 5),
    (3, 4),
    (4, 5),
    (6, 5),
    (8, 9),
    (2, 10),
    (8, 2),
    (9, 10),
)


def bound(positions):
    """Necessary lower bound if a *single* pair had to describe all samples."""
    x = np.asarray(positions)
    if (
        x.ndim != 2
        or x.shape[1] != 2
        or not len(x)
        or not (
            np.isfinite(x).all() and np.all(x[:, 0] > 0) and np.all(x[:, 1] > x[:, 0])
        )
    ):
        raise ValueError("invalid measured positions")
    hi, lo = x.max(axis=0), x.min(axis=0)
    return dict(
        lower_relative=((hi - lo) / (hi + lo)).tolist(),
        lower_cm1=(hi * 0.99).tolist(),
        upper_cm1=(lo * 1.01).tolist(),
    )


def _lift(a):
    a = np.asarray(a)
    if (
        a.shape[-2:] != (12, 12)
        or not np.isrealobj(a)
        or not (
            np.isfinite(a).all()
            and np.allclose(a, a.swapaxes(-2, -1), atol=1e-11, rtol=0)
        )
    ):
        raise ValueError("invalid scalar operator")
    return _spin_map(a)


def _spin_map(a):
    """Unsigned scalar AO gauge, including nonsymmetric cross-basis overlaps."""
    from pyscf import gto

    u = (
        block_diag(f, d)
        for f, d in zip(gto.mole.sph2spinor_l(3), gto.mole.sph2spinor_l(2), strict=True)
    )
    return sum(t.conj().T @ a @ t for t in u)


def _delta(test, ref):
    out = {}
    for k, tol in (("bands_cm1", 1e-7), ("oscillator_strength", 1e-10)):
        x, y = map(np.asarray, (test[k], ref[k]))
        if x.shape != (5,) or y.shape != (5,):
            raise ValueError("missing optical branch")
        error = float(np.max(abs(x - y)))
        if not error < tol:
            raise ArithmeticError(f"failed gauge replay of {k}")
        out[k] = error
    return out


def _read(folder, row, name, aux):
    from pyscf import df

    i = row["case"]
    mol = ce_environment.molecule(ce_angles.geometry("B_dir")[4][:8], oxygen_basis=name)
    fit = df.addons.make_auxmol(mol, aux)
    key = json.dumps([mol._basis, mol._ecp, fit._basis], sort_keys=True).encode()
    host = row["ground"]["host"]
    if (mol.nao, fit.nao, hashlib.sha256(key).hexdigest()) != (
        host["nao"],
        host["naux"],
        host["basis_sha256"],
    ):
        raise ValueError("incorrect basis identity")
    path = folder / f"shell{i}.npz"
    digest = ce_structure.sha(path)
    if i >= len(ce_shells.SETTINGS) and digest != row["frame_sha256"]:
        raise ValueError("changed diffuse orbitals")
    with np.load(path) as f:
        frames = {k: f[k] for k in ("host", "ghost")}
    s = mol.intor_symmetric("int1e_ovlp")
    metric = {k: ce_grid128._metric(c, s) for k, c in frames.items()}
    with mol.with_common_orig(mol.atom_coord(0)):
        dip = -mol.intor_symmetric("int1e_r", comp=3)
    c = frames["host"]
    return mol, frames, digest, metric, _lift(c.T @ dip @ c)


def doublets(left, right, cross):
    """Principal overlaps of equally ordered Kramers subspaces in different AOs."""
    if left.shape != (24, 24) or right.shape != (24, 24) or cross.shape != (12, 12):
        raise ValueError("expected full frames and cross metric")
    overlap = left.conj().T @ _spin_map(cross) @ right
    if not np.linalg.norm(overlap, 2) < 1 + 1.0e-10:
        raise ValueError("invalid overlap norm")
    return [
        np.linalg.svd(overlap[i : i + 2, i : i + 2], compute_uv=False) ** 2
        for i in range(0, 24, 2)
    ]


def _overlap(a, b, frames):
    from pyscf import gto

    ma, ca, ua = frames[a]
    mb, cb, ub = frames[b]
    s = gto.intor_cross("int1e_ovlp", ma, mb)
    data = {}
    for k in ("host", "ghost"):
        v = np.linalg.svd(ca[k].T @ s @ cb[k], compute_uv=False) ** 2
        if not (len(v) == 12 and v[0] < 1 + 1e-10 and v[-1] > 0.5):
            raise ArithmeticError("ambiguous scalar subspace")
        data[k] = v.tolist()
    spin = doublets(ua, ub, ca["host"].T @ s @ cb["host"])
    return dict(
        principal_cos2=data,
        doublet_cos2=np.array(spin).tolist(),
        retained=bool(min(spin[i][-1] for i in (0, 7, 8)) > 0.5),
    )


def _hashes(paths, files):
    sha = {str(p.relative_to(ROOT)): ce_structure.sha(p) for p in paths}
    for key, path in files.items():
        sha[str((HERE / f"ce_{key}.json").relative_to(ROOT))] = ce_structure.sha(path)
    return sha


def run(db, folder, records=None):
    files = {k: HERE / f"ce_{k}.json" for k in FILES}
    if records is not None:
        files = {k: records / f"{k}.json" for k in FILES}
    paths = [
        Path(__file__).resolve(),
        ce_film.FACTS,
        Path(ce_film.__file__).resolve(),
    ]
    sha = _hashes(paths, files)
    data = {k: json.loads(p.read_bytes()) for k, p in files.items()}
    shells, extra, grid = (data[k] for k in FILES[:3])
    original = shells["results"]
    rows = original + extra["results"]
    if (
        len(rows) != len(ce_shells.SETTINGS) + len(ce_diffuse.BASIS)
        or grid["ion126_reference"] != original[5]["ion"]["reference"]
    ):
        raise ValueError("different grid reference or missing cases")
    if grid["source"]["inputs"]["shell5.npz"] != ce_structure.sha(
        folder / "shell5.npz"
    ):
        raise ValueError("different parent of radial replay")
    e0 = ce_grid128._audit(original[0]["ion"], 126)
    e = ce_grid128._audit(grid["ion"], 128)
    ce_speed.check_ion(extra["ion"], original[0]["ion"])
    frames, results = {}, []
    for i, row in enumerate(rows):
        if row["case"] != i:
            raise ValueError("changed case order")
        if i < len(original):
            ce_speed.check_ion(row["ion"], original[0]["ion"])
            basis = ce_shells.SETTINGS[i][0]
            name = ce_shells.oxygen(basis)
            aux = row["source"]["auxiliary_basis"]
            if basis != row["source"]["oxygen_basis"]:
                raise ValueError("changed oxygen basis")
        else:
            name = basis = row["basis"]
            aux = extra["source"]["auxiliary_basis"]
            if basis != ce_diffuse.BASIS[i - len(original)]:
                raise ValueError("changed diffuse basis")
        mol, frame, digest, metric, mu = _read(folder, row, name, aux)
        field = _lift(row["matrix_Ha"])
        replay = _delta(ce_grid128._bands(e0, field, mu), row["bands"])
        bands = ce_grid128._bands(e, field, mu)
        _, states = np.linalg.eigh(field + np.diag(np.repeat(e, [6, 8, 4, 6])))
        frames[i] = (mol, frame, states)
        if i == 5:
            _delta(bands, grid["bands"])
        results.append(
            dict(
                case=i,
                basis=basis,
                auxiliary=aux["O"],
                frame_sha256=digest,
                metric=metric,
                replay=replay,
                bands=bands,
            )
        )
    # Only read the additional observation after all predictions are fixed.
    studies = dict(
        paterek=ce_efg.read(db), zapadlik=ce_mg.read(db), film=ce_film.read(db)
    )
    obs = ce_vertex.score(grid["ion"], db)
    for row in results:
        b = row["bands"]
        b.update(ce_precision.score(b["bands_cm1"], obs, studies))
    constraints = bound([results[0]["bands"][k]["observed_cm1"] for k in BULK])
    vertex = {}
    for kind in FILES[3:]:
        vertex[kind] = {
            k: ce_precision.score(v["bands_cm1"], obs, studies)["film"]
            for k, v in data[kind]["bands"].items()
        }
    comparisons = []
    for a, b in PAIRS:
        delta = {
            k: np.subtract(results[b]["bands"][k], results[a]["bands"][k]).tolist()
            for k in ("bands_cm1", "oscillator_strength")
        }
        comparisons.append(
            dict(
                start=a,
                stop=b,
                **_overlap(a, b, frames),
                delta=delta,
                centroid_change_cm1=rows[b]["increment"]["difference"]
                - rows[a]["increment"]["difference"],
            )
        )
    if sha != _hashes(paths, files):
        raise RuntimeError("input changed")
    return dict(
        sha256=sha,
        observations=studies["film"],
        common_bulk=constraints,
        static128=results,
        comparisons=comparisons,
        vertex_film=vertex,
    )


if __name__ == "__main__":
    import sys

    ce_structure.dump(
        sys.argv[3],
        run(
            sys.argv[1],
            Path(sys.argv[2]),
            Path(sys.argv[4]) if len(sys.argv) > 4 else None,
        ),
    )
