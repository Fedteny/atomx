"""He continuum-box test at fixed threshold, without comparing fitted shifts."""

import json
import resource
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from atomx.methods import spinor_sigma
from docs.nist_causal import gw
from docs.non_xas import xes


def run(radius):
    start = perf_counter()
    with patch.object(
        gw, "DFSolver", lambda *a, **kw: solver(*a, **(kw | dict(r_max=radius)))
    ):
        r = gw.parent(2, 100)
    bse = gw.bse
    v = bse.dipole(r, lmax=5)
    f = v.reference
    pa = v.pairs
    indices = [(f.keys.index(p), f.keys.index(h)) for p, h in pa]
    orbitals = dict(zip(f.keys, f.spinors, strict=True))
    a, b = bse.rpa._ph_kernels(pa, orbitals, f.cache, 2)
    d = bse.rpa._dipole_vector(pa, orbitals, f.cache.bsp_data)
    da, db = bse._correlation(f, indices, v.screening.blocks)
    a += da + np.diag(
        [f.energies[p] - f.energies[h] - v.screening.shift[0] for p, h in indices]
    )
    b += db
    mat = np.zeros_like(a)
    for order in (1, -2):
        ids = [i for i, (p, _) in enumerate(pa) if p[1] == order]
        x = spinor_sigma.matrix(f, [indices[i][0] for i in ids], 0, tile=192)
        mat[np.ix_(ids, ids)] = x.sigma
    diagonal = np.diag(mat.diagonal())
    out = dict(
        radius=radius,
        tdhf=gw.lines(v.tdhf),
        on_shell=gw.lines(v.bse),
        diagonal=gw.lines(bse.solve(a + diagonal, b, d)),
        full=gw.lines(bse.solve(a + mat, b, d)),
        offdiag_norm=np.linalg.norm(mat - diagonal),
        seconds=perf_counter() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    f.cache.release_shared_banks()
    return out


solver = gw.DFSolver
if __name__ == "__main__":
    p = Path(__file__)
    rows = []
    for radius in (50.0, 75.0, 100.0):
        row = run(radius)
        print(
            radius,
            [
                (row[k]["omega"][1], row[k]["strength"][1])
                for k in ("tdhf", "on_shell", "diagonal", "full")
            ],
            row["seconds"],
            flush=True,
        )
        rows.append(row)
    p.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha=xes.digest(p),
                sources=gw.sources(),
                kernel=xes.digest(Path(spinor_sigma.__file__)),
                runs=rows,
            ),
            allow_nan=False,
        )
        + "\n"
    )
