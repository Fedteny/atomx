"""Si all-k optical connection with a matched static BSE and source ablation."""

import argparse
import json
import os
import resource
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import linalg as la
from scipy.integrate import trapezoid

from atomx.methods import optical_connection as oc
from atomx.methods import periodic_feedback as pf
from atomx.methods import periodic_gw as gw
from docs.gw_p0 import cycle, cycle_input
from docs.non_xas import optics

HERE = Path(__file__).resolve().parent
CLOCK = time.perf_counter
BASE = cycle.HERE / "cycle.json"
MESH = (2, 3, 4, 6)


def sources():
    extra = [Path(m.__file__) for m in (oc, pf)] + [Path(__file__), BASE]
    return cycle.sources() | {
        str(p.relative_to(HERE.parents[1])): optics.digest(p) for p in extra
    }


def ratio(row):
    with np.load(optics.ARCHIVE, allow_pickle=False) as data:
        nk = data["nk"]
    x = optics.coordinates(nk)
    obs = (nk[:, 1] + 1j * nk[:, 2]) ** 2
    return trapezoid(x * np.asarray(row["imag"]), x) / trapezoid(x * obs.imag, x)


def rescore(a, source, volume):
    """Retain the identical BSE and change only the optical source."""
    w, v = la.eigh(a.h, driver="evd")
    np.testing.assert_allclose(w, a.omega, atol=1e-11, rtol=0)
    strength = np.sum(abs(v.conj().T @ source) ** 2, axis=1)
    return cycle.measure(replace(a, omega=w, source=source, strength=strength), volume)


def solve(model, links, nodes):
    t = CLOCK()
    solution = pf.solve(model, links=links, nodes=nodes, tol=1e-10)
    t1 = CLOCK()
    e, u = np.linalg.eigh(solution.h)
    o = model.nocc
    raw, minimum = links.finite_difference(model, u)
    connected = links.dipole(model, u)[:, o:, :o]
    frozen = gw._dipole(model, u)[:, o:, :o]
    hks = model.energies[:, :, None] * np.eye(e.shape[-1])
    variants = {}
    for name, h, bse in [
        ("ks", hks, False),
        ("qp", solution.h, False),
        ("full", solution.h, True),
    ]:
        out = pf.optical(model, h, links=links, bse=bse)
        variants[name] = cycle.measure(out, model.volume)
    t2 = CLOCK()
    src = frozen.reshape(-1, 3) * np.sqrt(2 / (3 * len(u)))
    variants["frozen_source"] = rescore(out, src, model.volume)
    del out
    variants["frozen_optics"] = cycle.measure(
        gw.optical(model, solution.h), model.volume
    )
    for result in variants.values():
        result["window_ratio"] = ratio(result)
    return dict(
        residuals=list(solution.residuals),
        gap_eV=(e[:, o].min() - e[:, o - 1].max()) * cycle.q_si.EV,
        minimum_overlap=[links.min_ks_overlap, minimum],
        correction_relative=np.linalg.norm(connected - frozen) / np.linalg.norm(frozen),
        raw_difference_relative=np.linalg.norm(raw - connected)
        / np.linalg.norm(connected),
        spectra=variants,
        solve_seconds=t1 - t,
        optical_seconds=t2 - t1,
        controls_seconds=CLOCK() - t2,
    )


def run(root, n):
    t = CLOCK()
    initial = os.getloadavg()[0]
    cpu = time.process_time()
    old = json.loads(BASE.read_bytes())
    if old["sources"] != cycle.sources():
        raise ValueError("baseline code differs")
    row = old["cases"][f"n{n}"]
    _, nb, gmax, nodes, kb = cycle.JOBS[f"n{n}"]
    if not kb or tuple(row["parameters"]) != cycle.JOBS[f"n{n}"]:
        raise ValueError("wrong baseline")
    b, blocks, v, d, source = cycle_input.load(root / f"s{n}", n, nb)
    if source["inputs_sha256"] != row["source"]["inputs_sha256"]:
        raise ValueError("SCF identity differs")
    t1 = CLOCK()
    model = gw.project(blocks, (n,) * 3, b, v, d, nocc=4, gmax=gmax)
    t2 = CLOCK()
    links = oc.build(model, (n,) * 3, b)
    t3 = CLOCK()
    result = solve(model, links, nodes)
    for observable in ("real", "imag", "moment"):
        np.testing.assert_allclose(
            result["spectra"]["ks"][observable],
            row["spectra"]["ks"][observable],
            atol=1e-9,
            rtol=0,
        )
    return dict(
        n=n,
        source=source,
        reciprocal=b.tolist(),
        parameters=row["parameters"],
        frozen_window_ratio=ratio(row["spectra"]["bse"]),
        **result,
        load_seconds=t1 - t,
        project_seconds=t2 - t1,
        links_seconds=t3 - t2,
        cpu=time.process_time() - cpu,
        wall=CLOCK() - t,
        rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        loads=[initial, os.getloadavg()[0]],
        affinity=sorted(os.sched_getaffinity(0)),
    )


def assemble(path):
    src = sources()
    cases = {}
    for n in MESH:
        d = json.loads((path / f"connection{n}.json").read_bytes())
        row = d["case"]
        if d["sources"] != src or row["n"] != n or row["residuals"][-1] >= 1e-10:
            raise ValueError(f"check case {n}")
        cases[f"n{n}"] = row
    return {"sources": src, "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--mesh", type=int, choices=MESH)
    a = parser.parse_args()
    if a.mesh is None and a.root is None:
        data = assemble(a.path)
        dest = a.path / "connection.json"
    elif a.mesh is not None and a.root is not None:
        source = sources()
        data = {"sources": source, "case": run(a.root, a.mesh)}
        if sources() != source:
            raise RuntimeError("source changed during run")
        dest = a.path / f"connection{a.mesh}.json"
    else:
        parser.error("pass both --mesh and --root, or omit both to assemble")
    dest.write_text(json.dumps(data, allow_nan=False) + "\n")
