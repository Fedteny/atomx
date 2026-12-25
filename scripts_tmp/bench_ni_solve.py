"""End-to-end Ni [Ar]3d8 DF ion-solve benchmark (threaded vs limits=1).

Arm = sys.argv[1] in {threaded, single}. Reports wall s, process CPU s,
and the converged 3d5/2 orbital energy as a physics anchor.
"""

import sys
import time

import numpy as np

from atomx.methods.dirac_fock import DFSolver, Subshell

arm = sys.argv[1]

subshells = [
    Subshell(n=1, kappa=-1, occupation=2),
    Subshell(n=2, kappa=-1, occupation=2),
    Subshell(n=2, kappa=1,  occupation=2),
    Subshell(n=2, kappa=-2, occupation=4),
    Subshell(n=3, kappa=-1, occupation=2),
    Subshell(n=3, kappa=1,  occupation=2),
    Subshell(n=3, kappa=-2, occupation=4),
    Subshell(n=3, kappa=3,  occupation=4),   # 3d3/2
    Subshell(n=3, kappa=-3, occupation=4),   # 3d5/2
]

limit = None if arm == "threaded" else 1
ctx = None
if limit is not None:
    from threadpoolctl import threadpool_limits

    ctx = threadpool_limits(limits=1)
    ctx.__enter__()

solver = DFSolver(Z=28, subshells=subshells, ns=120, ks=7, exchange="hf")

t0 = time.perf_counter()
c0 = time.process_time()
result = solver.solve(max_iter=60, tol=1e-7)
wall = time.perf_counter() - t0
cpu = time.process_time() - c0

if ctx is not None:
    ctx.__exit__(None, None, None)

# physics anchor: 3d5/2 orbital energy
e3d5 = result.orbital_energies.get("3d5/2")

print(f"arm={arm} wall={wall:.2f}s cpu={cpu:.2f}s iters={result.iterations} "
      f"converged={result.converged} e_3d5={e3d5!r}")
