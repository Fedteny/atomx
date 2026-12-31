"""Neutral V^N removal pole diagnostics for K, L2, L3. No observed energies as input."""

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from atomx.config.jj_coupling import JJConfig
from atomx.methods import hole_self_energy as se
from atomx.properties.transitions import k_emission as ke
from docs.nist_spin import breit
from docs.non_xas import xes

HERE = Path(__file__).resolve().parent
LABELS = {"K": "1s1/2", "L2": "2p1/2", "L3": "2p3/2"}
SPACES = {
    "primary": (160, 5, 4),
    "radial": (120, 5, 4),
    "angular": (160, 4, 4),
    "cutoff": (160, 5, 2),
    "radial_high": (200, 5, 4),
    "angular_high": (160, 6, 4),
    "cutoff_high": (160, 5, 8),
    "joint": (200, 6, 8),
}


def sources():
    paths = [
        Path(__file__).resolve(),
        Path(se.__file__).resolve(),
        Path(xes.__file__).resolve(),
        Path(breit.__file__).resolve(),
    ]
    paths.extend(
        xes.ROOT / "src/atomx" / p
        for p in (
            "methods/dirac_fock.py",
            "methods/mbpt.py",
            "numerics/bspline/dirac_assembly.py",
            "numerics/bspline/convol.py",
            "angular/coefficients.py",
            "angular/recoupling.py",
            "properties/transitions/k_emission.py",
            "constants.py",
        )
    )
    return {str(p.relative_to(xes.ROOT)): xes.digest(p) for p in paths}


def neutral(name, ns):
    z, m, c = xes.PANEL[name]
    p = ke._parent(z, c)
    result = ke.DiracFock(
        nuclear=ke.NuclearModel.FERMI,
        nuclear_mass_number=m,
        basis_order=11,
        breit=False,
        exchange_contraction="orbital",
        qed=False,
    ).solve(
        z,
        p,
        jj_configs=[JJConfig(p, 1.0)],
        ns=ns,
        use_physics_grid=False,
        r_max=75.0,
        tol=1e-9,
        orbital_tolerance=1e-8,
        max_iter=160,
    )
    if (
        not result.converged
        or result._bsp_data["ns"] != ns
        or result._bsp_data["ksp"] != 11
        or not result.residual <= 1e-9
        or not result.solver_diagnostics["undamped_orbital_update_norm"] <= 1e-8
    ):
        raise ValueError(f"unresolved DF reference {name}/{ns}")
    return result


def calculate(task):
    name, ns, keys = task
    t = time.perf_counter()
    r = neutral(name, ns)
    out = dict(
        energy_Ha=r.total_energy,
        eps_Ha=r.orbital_energies,
        residual=r.residual,
        update=r.solver_diagnostics["undamped_orbital_update_norm"],
        spinor_sha256=breit.spinor_hash(r.orbitals_by_subshell()),
        models={},
    )
    print(name, ns, "DF", time.perf_counter() - t, flush=True)
    for key in keys:
        t = time.perf_counter()
        _, l, scale = SPACES[key]
        rows, counts, error = se.removal_poles(
            r, LABELS.values(), lmax=l, ceiling=scale * r.Z**2
        )
        out["models"][key] = dict(
            gram=error,
            counts={str(k): v for k, v in counts.items()},
            terms_Ha={k: asdict(rows[label]) for k, label in LABELS.items()},
        )
        print(name, ns, key, time.perf_counter() - t, flush=True)
    se.ConvolCache(r._bsp_data).release_shared_banks()
    return name, str(ns), out


def run(workers, keys):
    before = sources()
    tasks = [
        (name, n, [k for k in keys if SPACES[k][0] == n])
        for name in xes.PANEL
        for n in sorted({SPACES[k][0] for k in keys})
    ]
    tasks.sort(key=lambda t: xes.PANEL[t[0]][0] * t[1] ** 2 * len(t[2]), reverse=True)
    cases = {name: {} for name in xes.PANEL}
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        for name, ns, data in pool.map(calculate, tasks):
            cases[name][ns] = data
    if before != sources():
        raise ValueError("source drift")
    return dict(sources=before, spaces={k: list(SPACES[k]) for k in keys}, cases=cases)


def validate(out):
    if (
        out["sources"] != sources()
        or out["spaces"] != {k: list(v) for k, v in SPACES.items()}
        or set(out["cases"]) != set(xes.PANEL)
    ):
        raise ValueError("model, source or panel drift")
    for name, grids in out["cases"].items():
        if set(grids) != {str(v[0]) for v in SPACES.values()}:
            raise ValueError("radial space drift")
        for ns, d in grids.items():
            if (
                set(d["models"]) != {k for k, v in SPACES.items() if str(v[0]) == ns}
                or not d["residual"] <= 1e-9
                or not d["update"] <= 1e-8
                or len(d["spinor_sha256"]) != 64
                or not np.isfinite(d["energy_Ha"])
                or not all(np.isfinite(v) and v < 0 for v in d["eps_Ha"].values())
            ):
                raise ValueError(f"invalid DF state {name}/{ns}")
            for key, q in d["models"].items():
                l = SPACES[key][1]
                if (
                    set(q["counts"]) != {str(k) for k in range(-l - 1, l + 1) if k}
                    or min(q["counts"].values()) <= 0
                    or not q["gram"] < 1e-7
                    or set(q["terms_Ha"]) != set(LABELS)
                ):
                    raise ValueError("invalid virtual basis or hole identities")
                for shell, v in q["terms_Ha"].items():
                    p = se.Pole(**v)
                    if (
                        not np.isfinite(list(v.values())).all()
                        or p.width < 0
                        or p.particle > 0
                        or p.scalar < 0
                        or p.closed < p.scalar - 1e-10
                        or (shell == "K" and p.width <= 0)
                    ):
                        raise ValueError("nonphysical pole")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    out = (
        json.loads((HERE / "kl.json").read_bytes())
        if args.replay
        else run(args.workers, SPACES)
    )
    args.output.write_text(json.dumps(validate(out), indent=2, allow_nan=False) + "\n")
