"""Reproduce positive-branch Dirac G0W0/BSE including both time orderings."""

import argparse
import json
import os
import resource
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from atomx.config.jj_coupling import JJConfig
from atomx.methods import spinor_bse as bse
from atomx.methods.dirac_fock import DFSolver, Subshell
from docs.nist_poles import fast
from docs.non_xas import xes

HERE = Path(__file__).resolve().parent
MASSES = {2: 4, 3: 7, 4: 9, 5: 11, 6: 12, 11: 23, 12: 24, 13: 27, 16: 32, 18: 40}
MESH = ((100, 5), (80, 5), (100, 6))
OUT = HERE / "gw.json"


def sources():
    return fast.sources() | {
        str(f.relative_to(xes.ROOT)): xes.digest(f)
        for f in [
            Path(__file__).resolve(),
            *(
                Path(t.__file__).resolve()
                for t in (bse, bse.gw, bse.rpa, bse.gw.compact_poles)
            ),
            *(
                xes.ROOT / "src/atomx" / n
                for n in (
                    "constants.py",
                    "angular/coefficients.py",
                    "numerics/bspline/convol.py",
                )
            ),
        ]
    }


def parent(z, ns):
    s = [Subshell(n=1, kappa=-1, occupation=2)]
    return DFSolver(
        z,
        s,
        ns=ns,
        ks=11,
        jj_configs=[JJConfig(s, 1.0)],
        exchange="hf",
        exchange_contraction="orbital",
        nuclear="fermi",
        nuclear_mass_number=MASSES[z],
        r_max=75.0,
        core_hole_stationary=True,
        include_breit=False,
        include_qed=False,
    ).solve(tol=1e-10, orbital_tolerance=1e-8, max_iter=160)


def lines(a):
    return dict(
        omega=a.omega[:4].tolist(),
        strength=a.strength[:4].tolist(),
        defect=a.defect,
        alpha=a.alpha(0).real,
        fsum=a.strength.sum(),
    )


def run(z, n, lmax):
    t = perf_counter()
    r = parent(z, n)
    t1 = perf_counter()
    ref = bse.gw.reference(r, lmax=lmax)
    t2 = perf_counter()
    v = bse._dipole(ref, ((1, -1),))
    t3 = perf_counter()
    s = v.screening
    e = ref.energies[0]
    sig, der = s.poles[0].at(e)
    if abs(sig - s.sigma[0]) + abs(1 / (1 - der) - s.residue[0]) >= 1e-9:
        raise ArithmeticError("pole replay")
    stamp = sha256(repr(ref.keys).encode())
    for value in (ref.spinors, ref.energies, r._bsp_data["tp"]):
        stamp.update(value.tobytes())
    out = dict(
        mesh=[z, n, lmax],
        spinors=stamp.hexdigest(),
        basis=len(ref.keys),
        ph=len(v.pairs),
        gram=ref.gram,
        residual=r.residual,
        undamped=r.solver_diagnostics["undamped_orbital_update_norm"],
        nucleus=r.solver_diagnostics["_nuclear_profile"],
        eps=e,
        sigma=s.sigma[0],
        Z=s.residue[0],
        min_Z=min(s.residue),
        poles=len(s.poles[0].weights),
        screening=s.checks,
        tdhf=lines(v.tdhf),
        bse=lines(v.bse),
        tda=lines(v.tda),
        seconds=[t1 - t, t2 - t1, t3 - t2, t3 - t],
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    ref.cache.release_shared_banks()
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    path = p.parse_args().output
    d = dict(
        sources=sources(),
        affinity=sorted(os.sched_getaffinity(0)),
        load=[os.getloadavg()[0]],
        cases=[],
    )
    for n, l in MESH:
        for z in MASSES:
            row = run(z, n, l)
            print(row["mesh"], row["seconds"][-1], row["bse"]["omega"][1], flush=True)
            d["cases"].append(row)
            if d["sources"] != sources():
                raise RuntimeError("sources changed")
            d["load"].append(os.getloadavg()[0])
            path.write_text(json.dumps(d, allow_nan=False) + "\n")
