"""Clean per-process eigh benchmark: one arm per process invocation.

Usage: bench_eigh_clean.py <n> <arm>   arm in {threaded, single}
Prints median wall ms / cpu ms over 7 reps after 2 warmups.
"""

import sys
import time

import numpy as np
import scipy.linalg as la

n = int(sys.argv[1])
arm = sys.argv[2]

rng = np.random.default_rng(0)
a = rng.standard_normal((n, n))
h = a @ a.T + n * np.eye(n)
b = np.eye(n) + 0.01 * rng.standard_normal((n, n))
b = b @ b.T + 0.1 * np.eye(n)


def call(limit):
    t0 = time.perf_counter()
    c0 = time.process_time()
    if limit is None:
        w = la.eigh(h, b, driver="gvd", check_finite=False)[0]
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=limit):
            w = la.eigh(h, b, driver="gvd", check_finite=False)[0]
    return time.perf_counter() - t0, time.process_time() - c0, w


call(None if arm == "threaded" else 1)
if arm == "threaded":
    time.sleep(0.2)
call(None if arm == "threaded" else 1)

walls, cpus = [], []
for _ in range(7):
    wall, cpu, w = call(None if arm == "threaded" else 1)
    assert np.all(np.isfinite(w))
    walls.append(wall)
    cpus.append(cpu)
    if arm == "threaded":
        time.sleep(0.2)  # let OpenBLAS spin bleed out outside the window

print(f"{np.median(walls)*1e3:.2f} {np.median(cpus)*1e3:.2f}")
