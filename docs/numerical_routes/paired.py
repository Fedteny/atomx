"""Replay the frozen five-workload comparison on Linux. See protocol.md."""

import argparse
import dataclasses
import hashlib
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

BASE = "ca64b1ee3bfde2611c61e179843f68cd2bcb5378"
TABLE = Path("tests/data/ne_native_1000eV.json")
SCRIPT = Path("scripts/rixs_sfc2_trrixs.py")
CASES = ("argon", "nickel", "radau", "mc", "trrixs")
HERE = Path(__file__).resolve()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def workload(case, arm):
    if case in ("argon", "nickel"):
        from atomx.methods.dirac_fock import DFSolver, Subshell, argon_subshells
        from atomx.numerics.bspline.dirac_assembly import build_dirac_matrices

        def calculate():
            shells = argon_subshells()
            if case == "nickel":
                shells += [Subshell(3, 2, 4), Subshell(3, -3, 4)]
            options = {} if arm == "A" else {"exchange_contraction": "orbital"}
            solver = DFSolver(
                18 if case == "argon" else 28,
                shells,
                ns=120,
                ks=7,
                kinetic_balance=True,
                starting_potential="tfda",
                exchange="hf",
                **options,
            )
            return solver.solve(tol=1e-8, orbital_tolerance=1e-7, max_iter=100)

        def collect(r):
            if not r.converged or r._bsp_data["ns"] != 120:
                raise ValueError("SCF did not converge on the declared basis")
            if r.calculation_spec.numerics.get("exchange_contraction", "standard") != (
                "standard" if arm == "A" else "orbital"
            ):
                raise ValueError("unexpected contraction")
            diagnostics = r.solver_diagnostics
            updates = [
                diagnostics[k + "_orbital_update_norm"] for k in ("undamped", "applied")
            ]
            if not np.all(np.asarray(updates) <= 1e-7):
                raise ValueError("failed native orbital update")
            _, metric = build_dirac_matrices(120, -1, r.Z, r._bsp_data)
            waves, states = [], []
            for k, items in sorted(r.orbitals_raw.items()):
                for i, (p, q, n) in enumerate(items):
                    waves.append(np.r_[p, q])
                    states.append((k, i, n))
            return (
                dict(
                    iterations=r.iterations,
                    total_Ha=r.total_energy,
                    updates=updates,
                    residual=r.residual,
                ),
                dict(
                    states=states,
                    waves=waves,
                    S=metric,
                    labels=sorted(r.orbital_energies),
                    energies=[r.total_energy]
                    + [r.orbital_energies[k] for k in sorted(r.orbital_energies)],
                ),
            )

        return calculate, collect

    if case == "trrixs":
        from scripts import rixs_sfc2_trrixs as s

        loss = np.linspace(-0.3, 0.7, 501)
        env = s.td.flat_top_envelope(5.0, 40.0, 210.0)
        args = (lambda t: s.A0 * env(t), 150.0, 15.0, 355.0, s.l3_resonance(), loss)

        def collect(r):
            center = s.centroid(loss, r[s.TRIPLET].sum(0))
            return dict(centroid_eV=center), dict(spectrum=r, centroid=center)

        return lambda: s.spectrum(*args), collect

    from atomx.xfel import CompiledRateTable, Pulse
    from atomx.xfel.kinetics import GaussianPulse, KineticGraph

    data = json.loads(TABLE.read_text())
    base = {(1, -1): 2, (2, -1): 2, (2, 1): 2, (2, -2): 4}
    if case == "radau":
        graph = KineticGraph.from_rate_table(data, base)
        pulse = GaussianPulse(1000.0, 1e20, 10.0)

        def collect(r):
            fields = {
                key: getattr(r, key)
                for key in (
                    "times_fs",
                    "populations",
                    "charges",
                    "photons_absorbed",
                    "electrons_emitted",
                    "mean_charge",
                )
            }
            fields["metadata"] = json.dumps([r.state_ids, r.provenance], sort_keys=True)
            return dict(
                final_charge=r.mean_charge[-1], shape=r.populations.shape
            ), fields

        return lambda: graph.solve(pulse), collect

    model = CompiledRateTable(data, base)
    pulse = Pulse(1000.0, 1e20)

    def collect(r):
        return dict(mean_charge=r.mean_charge), dict(
            fields=json.dumps(dataclasses.asdict(r))
        )

    return (
        lambda: model.run(
            pulse, n_trajectories=100000, seed=7, n_bins=16, batch_size=10000
        ),
        collect,
    )


def measure(call):
    before = os.getloadavg()[0]
    start = time.perf_counter()
    cpu = time.process_time()
    value = call()
    cpu = time.process_time() - cpu
    wall = time.perf_counter() - start
    return value, dict(
        wall_s=wall,
        cpu_s=cpu,
        load=[before, os.getloadavg()[0]],
        peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )


def worker(case, arm, output):
    import numba
    import scipy
    from threadpoolctl import threadpool_info

    import atomx

    if Path(atomx.__file__).resolve().parent != Path.cwd() / "src/atomx":
        raise ValueError("wrong source root")
    call, collect = workload(case, arm)
    result, first = measure(call)
    del result
    result, warm = measure(call)
    info, arrays = collect(result)
    pools = [
        (p["internal_api"], p["version"], p["num_threads"])
        for p in threadpool_info()
        if p["user_api"] == "blas"
    ]
    if any(n != 1 for _, _, n in pools) or len(os.sched_getaffinity(0)) != 1:
        raise ValueError("expected serial math and a pinned core")
    np.savez(output, **arrays)
    print(
        json.dumps(
            dict(
                arm=arm,
                first=first,
                warm=warm,
                observation=info,
                runtime=[
                    platform.python_version(),
                    np.__version__,
                    scipy.__version__,
                    numba.__version__,
                    pools,
                ],
            ),
            allow_nan=False,
        )
    )


def compare(ref, actual):
    if set(ref) != set(actual):
        raise ValueError("different outputs")
    for k in ref:
        a, b = ref[k], actual[k]
        if a.dtype != b.dtype or a.shape != b.shape:
            raise ValueError(f"mismatched {k}")
        if a.dtype.kind in "fc" and not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError(f"nonfinite {k}")
        if (
            k not in {"energies", "waves", "spectrum", "centroid"}
            and a.tobytes() != b.tobytes()
        ):
            raise ValueError(f"changed {k}")
    if "waves" in ref:
        diff = ref["waves"] - actual["waves"]
        distance = np.sqrt(np.maximum(0, np.sum(diff * (diff @ ref["S"]), axis=1)))
        error = np.max(abs(ref["energies"] - actual["energies"]))
        if not (error <= 1e-8 and distance.max() <= 1e-7):
            raise ValueError(f"energy {error}, S distance {distance.max()}")
        return dict(max_energy_Ha=error, max_signed_wave_S=distance.max())
    if "spectrum" in ref:
        shape = np.max(abs(ref["spectrum"] - actual["spectrum"]))
        center = abs(float(ref["centroid"] - actual["centroid"]))
        if shape > 3e-11 * max(1.0, abs(ref["spectrum"]).max()) or center > 1e-10:
            raise ValueError(f"spectrum {shape}, centroid {center}")
        return dict(max_intensity=shape, centroid_eV=center)
    return dict(byte_identical=True)


def run(case, roots, output, cpu):
    records = []
    env = dict(
        os.environ,
        PYTHONPATH="src:.",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        PYTHONHASHSEED="0",
    )
    for index, arm in enumerate("ABBA"):
        path = output / f"{case}{index}.npz"
        cmd = [
            "taskset",
            "-c",
            str(cpu),
            sys.executable,
            str(HERE),
            "--worker",
            case,
            arm,
            str(path),
        ]
        raw = subprocess.check_output(cmd, cwd=roots[arm], env=env, text=True)
        record = json.loads(raw)
        with np.load(output / f"{case}0.npz") as ref, np.load(path) as actual:
            record["errors"] = compare(ref, actual)
        records.append(record)
        t = record["warm"]
        print(case, arm, round(t["wall_s"], 4), record["errors"], flush=True)
        if record["runtime"] != records[0]["runtime"]:
            raise ValueError("runtime mismatch")
        if max(t["load"]) > 8 or t["cpu_s"] / t["wall_s"] < 0.85:
            return dict(records=records, controlled=False)
    ratios = [
        records[i]["warm"]["wall_s"] / records[j]["warm"]["wall_s"]
        for i, j in ((0, 1), (3, 2))
    ]
    return dict(
        records=records,
        controlled=True,
        paired=ratios,
        median=statistics.median(ratios),
        both_faster=min(ratios) > 1,
    )


def sources(root):
    paths = [*sorted((root / "src/atomx").rglob("*.py")), root / TABLE, root / SCRIPT]
    return {p.relative_to(root).as_posix(): digest(p) for p in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpu", type=int, default=10)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    args = parser.parse_args()
    roots = {"A": args.base.resolve(), "B": args.candidate.resolve()}
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    a, b = map(sources, roots.values())
    if a.keys() != b.keys() or a[str(TABLE)] != b[str(TABLE)]:
        raise ValueError("use clean snapshot directories with identical input tables")
    report = dict(
        base=BASE,
        runner=digest(HERE),
        table_sha256=a[str(TABLE)],
        cpu=args.cpu,
        machine=next(
            x.split(":")[1].strip()
            for x in Path("/proc/cpuinfo").read_text().splitlines()
            if x.startswith("model name")
        ),
        python_tree_sha256=[
            hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()
            for m in (a, b)
        ],
        changes={f: [a[f], b[f]] for f in a if a[f] != b[f]},
        cases={},
    )
    if (
        report["python_tree_sha256"][0]
        != "16e0ceaf37bb61b2515c17792675f3b6e67b530c45138ab6fbfbe103bc59cb4f"
    ):
        raise ValueError("baseline source or input mismatch")
    for case in args.cases:
        data = run(case, roots, out, args.cpu)
        report["cases"][case] = data
        (out / "results.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        if not data["controlled"]:
            raise SystemExit(
                "load guard failed, retain diagnostics and retry on idle machine"
            )
    if a != sources(roots["A"]) or b != sources(roots["B"]):
        raise ValueError("source drift during measurement")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(*sys.argv[2:])
    else:
        main()
