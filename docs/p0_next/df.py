"""Ne from a fresh Dirac–Fock solver to the complete MBPT(2) energy."""
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np


class _ExchangeMemo:
    """One immutable bank and one exact source snapshot per exchange layout.

    Only the diagnostic worker uses this adapter. One solve, one process,
    no concurrent writers. The contraction result is read-only to DFSolver.
    """

    def __init__(self, contract):
        self.contract = contract
        self.last = {}
        self.calls = self.hits = 0

    def __call__(self, bank, density, ns, ks, ks_right=None, symmetric_output=False):
        self.calls += 1
        key = (id(bank), ns, ks, ks_right, symmetric_output, density.dtype, density.shape)
        snapshot = density.tobytes()
        previous = self.last.get(key)
        if previous is not None and previous[0] is bank and previous[1] == snapshot:
            self.hits += 1
            return previous[2]
        result = self.contract(bank, density, ns, ks, ks_right,
                               symmetric_output=symmetric_output)
        self.last[key] = (bank, snapshot, result)
        return result


RTOL = 1e-11
ATOL = 1e-13


def _native_residuals(core):
    """Independent full closed-core V^N fields in the boundary-reduced metric."""
    from scipy.linalg import cholesky, solve_triangular

    from atomx.methods.mbpt import _build_closed_shell_fock

    bd = core._bsp_data
    n = bd["ns"]
    keep = np.r_[1:bd["nsp"] - 2, n + 1:n + bd["nsq"] - 2]
    grid = np.ix_(keep, keep)
    occupied = core.orbitals_by_subshell()
    residuals = []
    gram_error = []
    for kappa in core.orbitals_raw:
        shells = [s for s in core.subshells if s.kappa == kappa]
        h, s = _build_closed_shell_fock(core, kappa, potential_mode="VN")
        h, s = h[grid], s[grid]
        h = np.tril(h) + np.tril(h, -1).T
        x = np.column_stack([np.concatenate(occupied[a.n, kappa][:2])[keep]
                             for a in shells])
        energies = np.array([core.orbital_energies[a.label] for a in shells])
        raw = h @ x - (s @ x) * energies
        dual = solve_triangular(cholesky(s, lower=True), raw, lower=True)
        residuals.extend(np.linalg.norm(dual, axis=0))
        gram_error.extend((x.T @ s @ x - np.eye(len(shells))).ravel())
    return np.asarray(residuals), np.asarray(gram_error)


def prepare(arm, *, exchange_contraction="standard"):
    from atomx.methods.dirac_fock import DFSolver, neon_subshells
    from atomx.methods.mbpt import mbpt2_energy
    from atomx.numerics.bspline import convol

    if arm not in ("A", "B"):
        raise ValueError(arm)

    def call():
        memo = _ExchangeMemo(convol._convol_case4_t)
        context = (patch.object(convol, "_convol_case4_t", memo)
                   if arm == "B" else nullcontext())
        with context:
            core = DFSolver(
                Z=10, subshells=neon_subshells(), ns=80, ks=7, exchange="hf",
                kinetic_balance=True, exchange_contraction=exchange_contraction,
            ).solve(tol=1e-8, max_iter=100)
        call.memo_counts = (memo.hits, memo.calls)
        del context, memo
        if not core.converged:
            raise RuntimeError("Ne reference did not converge")
        return core, mbpt2_energy(core, kappa_max=4)

    def extract(result):
        core, e2 = result
        native, gram_error = _native_residuals(core)
        if max(native) > 1e-8 or max(abs(gram_error)) > 1e-12:
            raise ValueError("Ne failed native-metric stationarity or orthonormality")
        return {
            "id_spinors": np.asarray(list(core.orbitals_by_subshell())),
            "id_labels": np.asarray(list(core.orbital_energies)),
            "id_iterations": core.iterations,
            "id_pairs": np.asarray(list(e2.pair_contributions)),
            "id_counts": np.asarray(list(e2.n_virtuals.items())),
            "signed_spinors": np.asarray([o[:2] for o in core.orbitals_by_subshell().values()]),
            "orbital_Ha": np.asarray(list(core.orbital_energies.values())),
            "scf_residual": core.residual,
            "stationarity_Ha": native,
            "gram_error": gram_error,
            "hf_Ha": core.total_energy,
            "pair_Ha": np.asarray(list(e2.pair_contributions.values())),
            "total_Ha": e2.correlation_energy,
        }

    return call, extract


def _worker(tag, output):
    """Single-process replay. O reports the existing optional orbital contraction."""
    import json
    import os
    import resource
    import time
    from pathlib import Path

    import numba
    from threadpoolctl import threadpool_info

    if tag not in ("A1", "B1", "B2", "A2", "O"):
        raise ValueError(tag)
    arm = tag[0] if tag != "O" else "A"
    call, extract = prepare(arm, exchange_contraction="orbital" if tag == "O" else "standard")
    call()
    load = os.getloadavg()[0]
    start = time.perf_counter()
    cpu = time.process_time()
    result = call()
    elapsed = time.perf_counter() - start
    cost = time.process_time() - cpu
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    loads = [load, os.getloadavg()[0]]
    pools = [p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"]
    if os.sched_getaffinity(0) != {4} or numba.get_num_threads() != 1 or any(t != 1 for t in pools):
        raise ValueError("use CPU 4 and serial BLAS/Numba")
    if peak > 2048:
        raise MemoryError("exceeded 2 GiB")
    arrays = extract(result)
    np.savez(Path(output) / (tag + ".npz"), **arrays)
    errors, failed = {}, []
    with np.load(Path(output) / "A1.npz") as reference:
        if set(arrays) != set(reference):
            raise ValueError("output schema changed")
        for key, val in arrays.items():
            ref, val = reference[key], np.asarray(val)
            if ref.shape != val.shape or ref.dtype != val.dtype:
                raise ValueError(key)
            if key.startswith("id_"):
                np.testing.assert_array_equal(val, ref, err_msg=key)
            else:
                if not np.all(np.isfinite(val)):
                    raise ValueError(key)
                errors[key] = float(np.max(np.abs(val - ref)))
                if not np.allclose(val, ref, rtol=RTOL, atol=ATOL):
                    failed.append(key)
    print(json.dumps(dict(tag=tag, wall=elapsed, cpu=cost, peak_MiB=peak,
                          load=loads, guard=max(loads) <= 8 and cost / elapsed >= .85,
                          hits=call.memo_counts, max_abs=errors, failed=failed)))
    if failed and tag != "O":
        raise ValueError(failed)


if __name__ == "__main__":
    import sys

    _worker(*sys.argv[1:])
