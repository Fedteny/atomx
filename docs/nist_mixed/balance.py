"""Independent unequal-order Ba VN test with a fixed radial boundary."""

import json
import resource
import sys
import time
from dataclasses import asdict
from pathlib import Path

from atomx.methods.dirac_fock import DFSolver
from docs.nist_mixed import outer, refine
from docs.nist_next import run
from docs.nist_spin import breit
from docs.non_xas import xes


def sources():
    return refine.sources() | {"docs/nist_mixed/balance.py": xes.digest(Path(__file__))}


def solve(ns):
    start = time.perf_counter()
    before = sources()
    z, mass, c = run.NEW["Ba"]
    target = run.kl.ke._parent(z, c)
    solver = DFSolver(
        z,
        target,
        ns=ns,
        ks=11,
        kinetic_balance=True,
        jj_configs=[outer.JJConfig(target, 1.0)],
        exchange="hf",
        exchange_contraction="orbital",
        include_breit=False,
        include_qed=False,
        nuclear="fermi",
        nuclear_mass_number=mass,
        r_max=75.0,
        starting_potential="tfda",
        core_hole_stationary=True,
    )
    r = solver.solve(tol=1e-9, max_iter=160, orbital_tolerance=1e-8)
    ws = r._bsp_data
    print(
        "stationary",
        ns,
        r.converged,
        r.residual,
        r.iterations,
        r.total_energy,
        flush=True,
    )
    if not r.converged or (ws["ns"], ws["ksp"], ws["ksq"], ws["nsp"], ws["nsq"]) != (
        ns,
        10,
        11,
        ns - 1,
        ns,
    ):
        raise ArithmeticError("unresolved or unexpected neutral basis")
    cache = outer.cp.convol.ConvolCache(ws)
    occ, stacks, gram = outer.cp.virtual_basis(r, 11, cache)
    particle = outer.cp.particles(refine.LABELS.values(), occ, stacks, cache)
    terms = {}
    for h, label in refine.LABELS.items():
        values = outer.cp._holes(
            list(occ).index(label), list(occ.values()), stacks, cache
        )
        terms[h] = asdict(outer.cp.se.Pole(particle[label], *values))
    near = {}
    for k in (2, -1, -3):
        e = stacks[k][2]
        t = occ["3p3/2"].e + occ["4p1/2"].e - occ["3s1/2"].e
        j = int(e.searchsorted(t))
        near[str(k)] = dict(threshold_Ha=t, neighbors_Ha=e[j - 4 : j + 4].tolist())
    if sources() != before:
        raise RuntimeError("changed inputs")
    return dict(
        ns=ns,
        sources=before,
        nucleus=r.solver_diagnostics["_nuclear_profile"],
        energy_Ha=r.total_energy,
        eps_Ha=r.orbital_energies,
        near=near,
        update=r.solver_diagnostics["undamped_orbital_update_norm"],
        residual=r.residual,
        spinor_sha256=breit.spinor_hash(r.orbitals_by_subshell()),
        gram=gram,
        counts={str(k): len(v[2]) for k, v in stacks.items()},
        terms_Ha=terms,
        wall_s=time.perf_counter() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(
        json.dumps(solve(int(sys.argv[1])), allow_nan=False) + "\n"
    )
