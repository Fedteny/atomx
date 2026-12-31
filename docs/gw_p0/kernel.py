"""Fixed-spectrum direct-ring response on a shared He Galerkin subspace."""

import argparse
import json
import os
import resource
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from atomx.constants import HARTREE_EV
from atomx.methods import gw_response as response
from atomx.methods import pair_dyson as pair
from docs.gw_dyson import atomic, observations
from docs.nist_causal import gw, gw_score
from docs.non_xas import xes

MAIN = (3, 10)
JOBS = {"main": (MAIN, (3, 8), (3, 12), (2, 10), (4, 10)), "larger": ((5, 14),)}


@dataclass(frozen=True)
class Contracted(response.gw.Reference):
    """All eigenvectors of DHF in the specified contracted radial space."""

    parent_sha256: str
    size_per_kappa: int


def sources():
    modules = (
        response,
        response.gw_vertex,
        response.gw_vertex_columns,
        pair,
        observations,
        gw_score,
    )
    return atomic.sources() | {
        str(p.relative_to(xes.ROOT)): xes.digest(p)
        for p in (
            Path(__file__).resolve(),
            *(Path(x.__file__).resolve() for x in modules),
        )
    }


def digest(f):
    h = sha256(repr(f.keys).encode())
    for a in (f.spinors, f.energies, f.cache.bsp_data["tp"]):
        h.update(a.tobytes())
    return h.hexdigest()


def contracted(result, lmax, n):
    """Retain 1s exactly and diagonalize the projected *DHF* virtual blocks."""
    if not isinstance(n, int) or n < 6:
        raise ValueError("need at least six radial states per kappa")
    f = response.gw.reference(result, lmax=lmax)
    if f.occupied != ((1, -1),):
        raise ValueError("need a 1s pair")
    grid = f.cache.bsp_data["gr"]
    pot = response.gw.projected_poles.SampledNuclearPotential(
        grid,
        np.array([result._nuclear_potential(r) for r in grid.flat]).reshape(grid.shape),
    )
    keys, spin, energies = list(f.occupied), list(f.spinors[:1]), list(f.energies[:1])
    gram = 0.0
    for order in dict.fromkeys(t[1] for t in f.keys):
        y, _ = pair._contract(f, pot, order, n, residual_p=True)
        start = int(order == -1)
        ids = [i for i, t in enumerate(f.keys) if i and t[1] == order]
        ws = f.cache.bsp_data
        w = np.tile(ws["grw"].ravel(), 2)
        t = pair._values(y[start:], ws).reshape(n - start, -1)
        x = pair._values(f.spinors[ids], ws).reshape(len(ids), -1)
        coeff = (t * w) @ x.T
        gram = max(gram, float(abs(coeff @ coeff.T - np.eye(len(coeff))).max()))
        if not gram < 1e-7:
            raise ArithmeticError("contracted metric")
        h = (coeff * f.energies[ids]) @ coeff.T
        e, u = np.linalg.eigh(h)
        keys.extend([(-i - 1, order) for i in range(n - start)])
        spin.extend(np.einsum("ij,jkl->ikl", u.T, y[start:]))
        energies.extend(e)
    return Contracted(
        tuple(keys),
        1,
        np.array(spin),
        np.array(energies),
        f.cache,
        gram,
        f.nuclear_charge,
        lmax,
        None,
        digest(f),
        n,
    )


def _record(row):
    return dict(
        omega=row.omega[:4].tolist(),
        strength=row.strength[:4].tolist(),
        fsum=float(row.strength.sum()),
        alpha=float(row.alpha(0.0).real),
        defect=float(row.defect),
    )


def _dynamic(m):
    row = m.lowest()
    norm = (row.x**2 - row.y**2).sum(axis=0)
    if not np.max(abs(norm + row.auxiliary_norm - 1)) < 1.0e-8:
        raise ArithmeticError("inconsistent signed normalization")
    return dict(
        omega=row.omega.tolist(),
        strength=row.strength.tolist(),
        fsum=m.fsum,
        alpha=m.alpha(0.0),
        primary=norm.tolist(),
        auxiliary=row.auxiliary_norm.tolist(),
        residual=row.residual.tolist(),
        x=row.x.tolist(),
        y=row.y.tolist(),
        poles=sum(len(t.poles) for t in m.blocks),
        threshold=m.threshold,
        adiabatic=_record(m.adiabatic()),
    )


def run(mesh, transport, split):
    load = os.getloadavg()[0]
    cpu = process_time()
    begin = perf_counter()
    f = contracted(gw.parent(2, 100), *mesh)
    t1 = perf_counter()
    model = response.build(f, transport=transport, split=split)
    t2 = perf_counter()
    rows = dict(
        tdhf=_record(model.tdhf), fixed=_dynamic(model.fixed), full=_dynamic(model.full)
    )
    elapsed = perf_counter() - begin
    f.cache.release_shared_banks()
    return dict(
        mesh=list(mesh),
        transport=transport,
        split=split,
        spinors=digest(f),
        parent=f.parent_sha256,
        gram=f.gram,
        dim=len(model.pairs),
        elapsed=elapsed,
        cpu=process_time() - cpu,
        stage_s=[t1 - begin, t2 - t1, elapsed - (t2 - begin)],
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        load=[load, os.getloadavg()[0]],
        **rows,
    )


def benchmark():
    """One shared warm-up, then two balanced blocks. Same Hamiltonian and checks."""
    run(MAIN, "boost", True)
    items = []
    for split in (False, True, True, False, True, False, False, True):
        data = run(MAIN, "boost", split)
        items.append(data)
        print(split, data["elapsed"], flush=True)
    worst = 0.0
    for row in items[1:]:
        if row["spinors"] != items[0]["spinors"]:
            raise ArithmeticError("reference drift")
        for key in ("fixed", "full"):
            a, b = items[0][key], row[key]
            for q in ("omega", "strength", "primary", "alpha", "fsum"):
                worst = max(worst, float(np.max(abs(np.asarray(a[q]) - b[q]))))
            for q in ("x", "y"):
                x = np.asarray(a[q])
                y = np.asarray(b[q])
                sign = np.sign((np.asarray(a["x"]) * b["x"]).sum(axis=0))
                worst = max(worst, float(abs(x - y * sign).max()))
    if not worst < 1e-7:
        raise ArithmeticError("parity decomposition mismatch")
    metrics = [
        {k: d[k] for k in ("split", "elapsed", "cpu", "stage_s", "peak_KiB", "load")}
        for d in items
    ]
    return dict(max_error=worst, spinors=items[0]["spinors"], measurements=metrics)


def scores(data):
    target = gw_score.observed()[2]
    for row in data:
        for key in ("tdhf", "fixed", "full"):
            x = row[key]
            roots = [i + int(x["strength"][i + 1] > x["strength"][i]) for i in (0, 2)]
            x.update(
                roots=roots,
                error_eV=[
                    x["omega"][a] * HARTREE_EV - target[j]["eV"]
                    for j, a in enumerate(roots)
                ],
                error_f=[
                    x["strength"][a] - observations.HE_F[j + 2].value
                    for j, a in enumerate(roots)
                ],
                error_alpha=x["alpha"] - observations.HE_ALPHA.value,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=(*JOBS, "bench", "assemble"))
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    src = sources()
    out = args.directory / (args.job + ".json")
    data = dict(sources=src, cpus=sorted(os.sched_getaffinity(0)))
    if args.job == "assemble":
        runs = {}
        for name in (*JOBS, "bench"):
            batch = json.loads((args.directory / (name + ".json")).read_bytes())
            if batch.pop("sources") != src:
                raise ValueError("source changed")
            runs[name] = batch
        data = dict(sources=src, **runs)
        out = args.directory / "kernel.json"
    elif args.job == "bench":
        data.update(benchmark())
    else:
        t = perf_counter()
        rows = []
        for mesh in JOBS[args.job]:
            for path in ("ph", "boost"):
                case = run(mesh, path, True)
                print(mesh, path, case["elapsed"], case["peak_KiB"], flush=True)
                rows.append(case)
        scores(rows)
        data.update(cases=rows, wall=perf_counter() - t)
    if sources() != src:
        raise ValueError("source changed during run")
    with out.open("x") as stream:
        stream.write(json.dumps(data, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
