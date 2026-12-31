"""Rebuild a periodic LQSGW → singlet BSE segment and score the Si archive."""

import argparse
import json
import os
import resource
import time
from pathlib import Path

import numpy as np

from atomx.methods import periodic_gw as gw
from docs.gw_dyson import q_si
from docs.gw_p0 import cycle_input, si_projector
from docs.non_xas import optics

HERE = Path(__file__).resolve().parent
CLOCK = time.perf_counter
JOBS = {
    "n2": (2, 8, 1.55, 32, True),
    "n3": (3, 8, 1.55, 32, True),
    "n4": (4, 8, 1.55, 32, True),
    "n6": (6, 8, 1.55, 32, True),
    "bare": (2, 8, 1.55, 32, False),
    "bands": (2, 14, 1.55, 32, True),
    "fields": (2, 8, 2.0, 32, True),
    "nodes": (2, 8, 1.55, 64, True),
}


def sources():
    modules = [gw, cycle_input, si_projector, q_si, optics, gw.band_bse, optics.bo]
    paths = [Path(m.__file__) for m in modules] + [
        Path(__file__),
        optics.ARCHIVE,
        Path(gw.__file__).parents[1] / "embedding/density_vertices.py",
        Path(gw.__file__).parent / "finite_q.py",
    ]
    return {str(p.relative_to(HERE.parents[1])): optics.digest(p) for p in paths}


def save_projection(path, model):
    items = dict(
        energies=model.energies,
        vxc=model.vxc,
        dipole=model.dipole,
        nocc=model.nocc,
        volume=model.volume,
    )
    for j, q in enumerate(model.transfers):
        items[f"p{j}"] = q.partner
        items[f"f{j}"] = q.fields
        items[f"v{j}"] = q.vertex
        items[f"h{j}"] = -1 if q.head is None else q.head
    np.savez_compressed(path, **items)


def load_projection(path):
    with np.load(path, allow_pickle=False) as data:
        blocks = []
        for j in range(len(data["energies"])):
            head = int(data[f"h{j}"])
            blocks.append(
                gw.Transfer(
                    data[f"p{j}"],
                    data[f"f{j}"],
                    data[f"v{j}"],
                    None if head < 0 else head,
                )
            )
        return gw.Projection(
            data["energies"],
            data["vxc"],
            data["dipole"],
            int(data["nocc"]),
            float(data["volume"]),
            tuple(blocks),
        )


def measure(optical, volume):
    with np.load(optics.ARCHIVE, allow_pickle=False) as data:
        w, nk = data["omega"], data["nk"]
    # The sample energies, fixed eta and complex interpolation are unchanged.
    x = optics.coordinates(nk)
    ref = (nk[:, 1] + 1j * nk[:, 2]) ** 2
    eps = np.interp(x, w, optics.check(optical.omega, optical.strength, w, volume))
    exact = 2 * np.vdot(optical.source, optical.h @ optical.source).real
    if abs(exact - optical.moment) > 1e-8 or optical.residual > 1e-8:
        raise ArithmeticError("optical sum or residual")
    return dict(
        lowest_eV=optical.omega.min() * q_si.EV,
        roots=len(optical.omega),
        peak_eV=x[eps.imag.argmax()] * q_si.EV,
        moment=optical.moment,
        sum_defect=abs(exact - optical.moment),
        residual=optical.residual,
        score=optics.score(eps, ref),
        real=eps.real.tolist(),
        imag=eps.imag.tolist(),
    )


def solve(model, nodes, fast):
    t = CLOCK()
    out = gw.solve(
        model, nodes=nodes, batch=fast, history_size=6 if fast else 1, tol=1e-10
    )
    t2 = CLOCK()
    e = np.linalg.eigvalsh(out.h)
    z = np.linalg.eigvalsh(out.result.z)
    o = model.nocc
    hks = model.energies[:, :, None] * np.eye(e.shape[-1])
    stats = {}
    for name, h, bse in [
        ("ks", hks, False),
        ("qp", out.h, False),
        ("bse", out.h, True),
    ]:
        response = gw.optical(model, h, bse=bse)
        stats[name] = measure(response, model.volume)
        del response
    return out, dict(
        gap_eV=(e[:, o].min() - e[:, o - 1].max()) * q_si.EV,
        min_direct_eV=(e[:, o] - e[:, o - 1]).min() * q_si.EV,
        mu=out.result.mu,
        z_range=[z.min(), z.max()],
        hartree_change=np.max(abs(out.result.hartree)),
        residuals=list(out.residuals),
        iterations=len(out.residuals),
        spectra=stats,
        solve_seconds=t2 - t,
        optics_seconds=CLOCK() - t2,
    )


def run(root, case, *, fast=True, save=None):
    load = os.getloadavg()[0]
    c = time.process_time()
    t = CLOCK()
    n, nb, g, nodes, nl = JOBS[case]
    b, bl, v, d, source = cycle_input.load(root / f"s{n}", n, nb, nonlocal_velocity=nl)
    t1 = CLOCK()
    model = gw.project(bl, (n,) * 3, b, v, d, nocc=4, gmax=g, fast=fast)
    t2 = CLOCK()
    out, s = solve(model, nodes, fast)
    wall = CLOCK() - t
    cpu = time.process_time() - c
    if save:
        save_projection(save, model)
    return out, dict(
        case=case,
        parameters=JOBS[case],
        fast=fast,
        source=source,
        load_seconds=t1 - t,
        project_seconds=t2 - t1,
        **s,
        wall=wall,
        cpu=cpu,
        rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        loads=[load, os.getloadavg()[0]],
        affinity=sorted(os.sched_getaffinity(0)),
    )


def benchmark(root, case):
    # Warm both execution engines before measurement, including JIT setup.
    runs = []
    reference = None
    for tag in "BAABBA":
        out, report = run(root, case, fast=tag == "B")
        if reference is None:
            reference = out
            base = report
        errs = {
            k: float(np.max(abs(getattr(reference.result, k) - getattr(out.result, k))))
            for k in ("h", "z", "exchange", "correlation", "hartree")
        }
        errs["matrix"] = float(np.max(abs(reference.h - out.h)))
        errs["eps"] = max(
            float(
                np.max(abs(np.array(report["spectra"][s][k]) - base["spectra"][s][k]))
            )
            for k in ("real", "imag")
            for s in base["spectra"]
        )
        errs["moment"] = max(
            abs(report["spectra"][s]["moment"] - base["spectra"][s]["moment"])
            for s in base["spectra"]
        )
        if (
            max(v for k, v in errs.items() if k not in ("eps", "moment")) > 1e-8
            or max(errs.values()) > 1e-6
        ):
            raise ArithmeticError(errs)
        runs.append(
            dict(
                method=tag,
                errors=errs,
                **{
                    k: report[k]
                    for k in (
                        "wall",
                        "cpu",
                        "load_seconds",
                        "project_seconds",
                        "solve_seconds",
                        "optics_seconds",
                        "rss_KiB",
                        "iterations",
                        "loads",
                        "affinity",
                    )
                },
            )
        )
        print(tag, report["wall"], report["cpu"], max(errs.values()), flush=True)
    a, b, c, d = runs[2:]
    return dict(
        case=case,
        warmups=runs[:2],
        runs=runs[2:],
        guard=all(r["cpu"] / r["wall"] >= 0.95 for r in runs[2:]),
        ratios=[a["wall"] / b["wall"], d["wall"] / c["wall"]],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cases", nargs="+", choices=[*JOBS, "timing", "timing3"])
    args = p.parse_args()
    src = sources()
    for name in args.cases:
        if name in ("timing", "timing3"):
            row = benchmark(args.root, "n2" if name == "timing" else "n3")
        else:
            saved = args.root / "cycle.npz" if name == "n2" else None
            _, row = run(args.root, name, save=saved)
            print(name, row["wall"], row["gap_eV"], row["iterations"], flush=True)
        if src != sources():
            raise RuntimeError("source drift")
        (args.root / f"cycle_{name}.json").write_text(
            json.dumps(dict(result=row, sources=src), allow_nan=False) + "\n"
        )
