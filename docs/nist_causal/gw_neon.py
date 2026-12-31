"""Four occupied spinor channels in neutral neon, all positive roots."""

import json
import resource
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.nist_causal import gw
from docs.non_xas import xes


def neon(ns, lmax):
    t = perf_counter()
    s = [
        gw.Subshell(n=n, kappa=k, occupation=2 * abs(k))
        for n, k in ((1, -1), (2, -1), (2, 1), (2, -2))
    ]
    r = gw.DFSolver(
        10,
        s,
        ns=ns,
        ks=11,
        jj_configs=[gw.JJConfig(s, 1.0)],
        exchange="hf",
        exchange_contraction="orbital",
        nuclear="fermi",
        nuclear_mass_number=20,
        r_max=75.0,
        core_hole_stationary=True,
        include_breit=False,
        include_qed=False,
    ).solve(tol=1e-10, orbital_tolerance=1e-8, max_iter=160)
    v = gw.bse.dipole(r, lmax=lmax)
    f = v.reference
    q = v.screening
    trace = []
    for level in (0, 1):
        weights = v.bse.x[:, level] ** 2 - v.bse.y[:, level] ** 2
        trace.append(
            {
                str(h): float(
                    np.sum(
                        [
                            w
                            for w, (_, g) in zip(weights, v.pairs, strict=True)
                            if g == h
                        ]
                    )
                )
                for h in f.occupied
            }
        )
    out = dict(
        mesh=[ns, lmax],
        ph=len(v.pairs),
        residual=r.residual,
        undamped=r.solver_diagnostics["undamped_orbital_update_norm"],
        gram=f.gram,
        spinors=gw.fast.previous.breit.spinor_hash(r.orbitals_by_subshell()),
        modes=q.checks,
        min_Z=min(q.residue),
        eps=f.energies[:4].tolist(),
        shifts=q.shift[:4].tolist(),
        holes=trace,
        bse=gw.lines(v.bse),
        tdhf=gw.lines(v.tdhf),
        tda=gw.lines(v.tda),
        seconds=perf_counter() - t,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    f.cache.release_shared_banks()
    return out


if __name__ == "__main__":
    p = Path(__file__)
    rows = []
    for mesh in (
        (80, 3),
        (80, 4),
        (100, 4),
        (100, 5),
        (100, 6),
        (100, 7),
        (100, 8),
        (100, 9),
    ):
        v = neon(*mesh)
        rows.append(v)
        print(mesh, v["seconds"], v["bse"], v["tdhf"], flush=True)
        p.with_suffix(".json").write_text(
            json.dumps(
                dict(sha=xes.digest(p), sources=gw.sources(), runs=rows),
                allow_nan=False,
            )
            + "\n"
        )
