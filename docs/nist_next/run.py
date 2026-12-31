"""Compute independent KL diagrams, completely separated from the NIST import."""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np

from atomx.numerics.bspline.convol import ConvolCache
from atomx.properties.transitions import kl_manybody as kl
from docs.nist_p0 import kl as base
from docs.nist_spin import breit, qed
from docs.non_xas import xes

HERE = Path(__file__).resolve().parent
KR = xes.PANEL["Kr"][2]
PD = KR + " 4d10"
CD = PD + " 5s2"
XE = CD + " 5p6"
NEW = {
    "Sr": (38, 88, KR + " 5s2"),
    "Pd": (46, 106, PD),
    "Cd": (48, 114, CD),
    "Xe": (54, 132, XE),
    "Ba": (56, 138, XE + " 6s2"),
}
ALL = xes.PANEL | NEW
TASKS = {
    "h120": (120, ()),
    "h160": (160, ()),
    "v200": (200, (11, 10)),
    "v160": (160, (11,)),
}


def sources():
    paths = [Path(__file__).resolve(), Path(kl.__file__).resolve()]
    paths.extend(
        xes.ROOT / "src/atomx" / p
        for p in (
            "corrections/qed.py",
            "corrections/recoil.py",
            "corrections/specific_recoil.py",
            "physics/csf/breit_ci.py",
            "physics/csf/transverse.py",
            "potentials/nuclear.py",
            "corrections/stack.py",
        )
    )
    return (
        base.sources()
        | qed.sources()
        | {str(p.relative_to(xes.ROOT)): xes.digest(p) for p in paths}
    )


def compute(name, task):
    inputs = ALL[name]
    z, m, c = inputs
    ns, limits = TASKS[task]
    if limits:
        r = kl.neutral(*inputs, ns)
        out = dict(
            spinor_sha256=breit.spinor_hash(r.orbitals_by_subshell()),
            residual=r.residual,
            update=r.solver_diagnostics["undamped_orbital_update_norm"],
            energy_Ha=r.total_energy,
            eps_Ha=r.orbital_energies,
            nucleus=r.solver_diagnostics["_nuclear_profile"],
            partial={str(l): kl.correlations(r, l) for l in limits},
        )
    else:
        out = {}
        for hole in kl.LABELS:
            r, d = kl.vacancy(z, m, c, hole, ns)
            d.update(breit.operators(r, hole, m * breit.U_ME))
            if not np.isfinite(list(d["delta_Ha"].values())).all():
                raise ArithmeticError("invalid magnetic or recoil terms")
            out[hole] = d
    ConvolCache(r._bsp_data).release_shared_banks()
    return out


def task_file(name, task, folder):
    before = sources()
    start = time.perf_counter()
    cpu = time.process_time()
    data = compute(name, task)
    if sources() != before:
        raise ValueError("source drift")
    record = dict(name=name, inputs=ALL[name], task=task, sources=before, result=data)
    target = folder / f"{name}-{task}.json"
    target.write_text(json.dumps(record, allow_nan=False) + "\n")
    print(
        name,
        task,
        time.perf_counter() - start,
        time.process_time() - cpu,
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", choices=ALL)
    ap.add_argument("task", choices=TASKS)
    ap.add_argument("folder", type=Path)
    a = ap.parse_args()
    task_file(a.name, a.task, a.folder)
