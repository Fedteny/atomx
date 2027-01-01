"""Ce IV closed-core attachment test. No observed energy enters the solve."""

from __future__ import annotations

import hashlib
import json
import os
import resource
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from atomx.constants import HARTREE_CM1
from atomx.methods.closed_core_gw import build_closed_core_gw
from atomx.methods.dirac_fock import DFSolver, Subshell
from docs.branch_physics import ce


def _score(energies):
    reference = json.loads(Path(__file__).with_name("ce_lines.json").read_text())
    lines = {}
    for i, j, nm in reference["pairs_nm"]:
        theory = float((energies[j] - energies[i]) * HARTREE_CM1)
        observed = 1.0e7 / nm
        lines[f"{i}-{j}"] = dict(
            measured_nm=nm,
            theory_cm1=theory,
            error_cm1=theory - observed,
            relative=theory / observed - 1,
        )
    return dict(
        lines=lines,
        mae_cm1=float(np.mean([abs(row["error_cm1"]) for row in lines.values()])),
        all_lines_within_one_percent=max(abs(row["relative"]) for row in lines.values())
        < 0.01,
    )


def solve(ns=50, lmax=16, cutoff=800.0):
    """Canonical spinors, radial basis, 24 diagonal levels (Ha) and diagnostics.

    Diagonal poles do not update the DF orbitals. Applying a host perturbation
    to this basis omits its feedback on screening and transition vertices.
    Quasiparticle residues are diagnostics, never populations.
    """
    t0, cpu0 = perf_counter(), process_time()
    load0 = os.getloadavg()[0]
    shells = [
        Subshell(n=i, kappa=ka, occupation=2.0 * abs(ka))
        for i, top in enumerate([0, 1, 2, 2, 1], 1)
        for ell in range(top + 1)
        for ka in (ell, -ell - 1)
        if ka
    ]
    solver = DFSolver(
        Z=58, subshells=shells, ns=ns, ks=9, starting_potential="tfda", nuclear="point"
    )
    core = solver.solve()
    if not core.converged:
        raise RuntimeError("Xe-like Ce V did not converge")
    t1 = perf_counter()
    identity = hashlib.sha256()
    for name in ("t", "tp", "gr", "grw"):
        identity.update(np.asarray(solver.bsp_data[name]).tobytes())
    orbitals = core.orbitals_by_subshell()
    for sh in shells:
        identity.update(
            repr(
                (sh.n, sh.kappa, sh.occupation, core.orbital_energies[sh.label])
            ).encode()
        )
        for p in orbitals[sh.n, sh.kappa][:2]:
            identity.update(p.tobytes())
    snapshot = f"CeV:Xe:point:DC:ns={ns}:ks=9:{identity.hexdigest()}"
    orbs, models, stats = build_closed_core_gw(
        core,
        ce.KEYS,
        lmax=lmax,
        cutoff=cutoff,
        reference_identity=snapshot,
        max_terms=30_000_000,
    )
    t2 = perf_counter()
    states, levels = [], []
    for key in ce.KEYS:
        model = models[key]
        e0 = model.reference_energy_Ha
        root = model.solve_dyson((e0 - 0.3, e0 + 0.1))
        levels.append(root.energy_Ha)
        states.append(
            dict(
                key=list(key),
                reference_Ha=e0,
                on_shell_Ha=e0 + model.evaluate(e0),
                energy_Ha=root.energy_Ha,
                shift_Ha=root.shift_Ha,
                residue=root.residue,
                residual_Ha=root.residual_Ha,
                poles=len(model.poles_Ha),
            )
        )
    if np.any(np.diff(levels) <= 0):
        raise ArithmeticError("Ce IV level assignment no longer applies")
    diag = np.repeat(np.array(levels) - min(levels), [2 * abs(k) for _, k in ce.KEYS])
    report = dict(
        ns=ns,
        lmax=lmax,
        cutoff_Ha=cutoff,
        reference=snapshot,
        core_Ha=core.total_energy,
        core_residual=core.residual,
        core_iterations=core.iterations,
        states=states,
        splittings_cm1=(np.diff(levels)[::2] * HARTREE_CM1).tolist(),
        **stats,
        **_score(levels),
    )
    t3 = perf_counter()
    report["timing"] = dict(
        load=[load0, os.getloadavg()[0]],
        wall_s=t3 - t0,
        cpu_s=process_time() - cpu0,
        core_s=t1 - t0,
        gw_s=t2 - t1,
        roots_and_scoring_s=t3 - t2,
        process_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return orbs, solver.bsp_data, diag, report


def compare(ns=50, lmax=16, cutoff=800.0):
    return solve(ns, lmax, cutoff)[-1]


def _source():
    result = ce.provenance()
    result["baseline"] = "c259c316d4e0be3d56f5f68f36d8d5e26f419079"
    root = Path(__file__).resolve().parents[2]
    for path in (
        "docs/branch_physics/ce_ion.py",
        "src/atomx/methods/closed_core_gw.py",
        "src/atomx/methods/mbpt.py",
        "src/atomx/methods/mbpt_transitions.py",
        "src/atomx/methods/rpa.py",
        "src/atomx/numerics/bspline/convol.py",
        "src/atomx/angular/coefficients.py",
    ):
        result["sha256"][path] = hashlib.sha256((root / path).read_bytes()).hexdigest()
    return result


if __name__ == "__main__":
    import sys

    source = _source()
    # Same fixed line assignments at every point. Repeat the production
    # calculation separately from the one-axis convergence checks.
    configs = [
        (50, 16, 800.0),
        (50, 16, 800.0),
        (50, 16, 800.0),
        (50, 6, 200.0),
        (50, 12, 200.0),
        (50, 16, 200.0),
        (80, 16, 800.0),
        (80, 20, 800.0),
        (80, 20, 3200.0),
        (100, 20, 3200.0),
    ]
    results = []
    for spec in configs:
        result = compare(*spec)
        results.append(result)
        print(spec, result["mae_cm1"], result["timing"]["wall_s"], flush=True)
    if _source() != source:
        raise RuntimeError("source changed during replay")
    with Path(sys.argv[1]).open("x") as output:
        json.dump(
            dict(source=source, results=results), output, indent=2, allow_nan=False
        )
        output.write("\n")
