"""Paired screened diagrams. The independent NR and VP components must not be summed."""

import argparse
import json
import os
import resource
from dataclasses import asdict
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from atomx.constants import ALPHA, HARTREE_EV
from atomx.methods import pair_screened as vp
from atomx.methods import pair_screened_nr as nr
from atomx.numerics import yk
from atomx.physics import dirac
from docs.gw_feedback import qed_ci
from docs.gw_p0 import lines

HERE = Path(__file__).resolve().parent
VP_RUNS = [
    (18, 140, 20, 64, False),
    (18, 140, 20, 64, True),
    (18, 180, 20, 64, True),
    (18, 140, 28, 64, True),
    (18, 140, 20, 96, True),
    (10, 140, 20, 64, True),
    (24, 140, 20, 64, True),
    (28, 140, 20, 64, True),
    (22, 140, 20, 64, False),
    (26, 140, 20, 64, False),
    (5, 140, 20, 64, False),
]
NR_RUNS = [(110, 1e-5, 32), (140, 1e-5, 32), (110, 1e-6, 48)]


def sources():
    files = [
        Path(__file__).resolve(),
        *(Path(m.__file__).resolve() for m in (nr, yk, dirac, lines)),
    ]
    xes = qed_ci.ar.xes
    return qed_ci.sources() | {
        str(p.relative_to(xes.ROOT)): xes.digest(p) for p in files
    }


def relativistic(z, ns, radial, spectral, wk):
    out = vp.screened_vp(z, ns=ns, radial=radial, spectral=spectral, with_wk=wk)
    result = {}
    for n, b in out.items():
        d = asdict(b)
        labels = d.pop("labels")
        result[str(n)] = dict(
            labels=labels,
            **{k: v.tolist() for k, v in d.items()},
            scaled=(b.total / (z * ALPHA) ** 3).tolist(),
        )
    return result


def expansion(ns, inner, order):
    result = {}
    for n, m in [(1, 1), (2, 1), (2, 3), (3, 1), (3, 3)]:
        b = nr.leading(n, m, ns=ns, inner=inner)
        row = dict(**asdict(b), a51=b.a51, a50=b.a50)
        if m == 3:
            f = nr.spin(n, ns=ns, inner=inner, order=order)
            row.update(spin=asdict(f), a50_fine=(b.a50 + f.fine).tolist())
        result[f"{n}_{m}"] = row
    return result


def matched(diagram, expansion_rows):
    """Only in the common point-Coulomb expansion, never used in the CI.

    Return G = E[Ha]/(Zα)^3 in the jj phase of screened_vp. In the LS
    convention the one-body spin orbit has a negative off-diagonal.
    The leading Uehling contact is already present in a50, so replace
    exactly that term by its finite-Zα counterpart.
    """
    z = diagram["inputs"][0]
    scale = (z * ALPHA) ** 3
    log = np.log((z * ALPHA) ** -2)
    results = {}
    for n, block in diagram["result"].items():
        rows = [expansion_rows[f"{n}_1"]]
        U = np.eye(1)
        if n != "1":
            rows.append(expansion_rows[f"{n}_3"])
            U = np.array([[1, np.sqrt(2)], [-np.sqrt(2), 1]]) / np.sqrt(3)
        scalar = np.diag([p["a51"] * log + p["a50"] for p in rows])
        if n != "1":
            t = rows[1]
            scalar[1, 1] += t["a50_fine"][1] - t["a50"]
            scalar[0, 1] = scalar[1, 0] = t["spin"]["mixing"]
        leading = U @ scalar @ U.T
        # The low-momentum loop changes +1/r12 by +4α³δ12/15, and
        # -Z/r by -4Zα³δ(r)/15. The latter acts on the perturbed state.
        ph = U @ np.diag([4 * p["pair_contact"] / 15 for p in rows]) @ U.T
        po = (
            U @ np.diag([-4 * p["nuclear_contact_derivative"] / 15 for p in rows]) @ U.T
        )
        residual = np.array(block["scaled"]) - (ph + po)
        results[n] = dict(
            leading=leading.tolist(),
            photon_contact=ph.tolist(),
            nuclear_contact=po.tolist(),
            vp_remainder=residual.tolist(),
            matched=(leading + residual).tolist(),
            photon_rel=float(
                np.linalg.norm(np.array(block["photon"]) / scale - ph)
                / np.linalg.norm(ph)
            ),
            nuclear_rel=float(
                np.linalg.norm(
                    (np.array(block["perturbed"]) + block["derivative"]) / scale - po
                )
                / np.linalg.norm(po)
            ),
        )
    return results


def calc(f, args):
    start = perf_counter()
    cpu = process_time()
    result = f(*args)
    return dict(
        inputs=args,
        result=result,
        wall=perf_counter() - start,
        cpu=process_time() - cpu,
    )


def score(rows):
    archive = lines.table()
    results = {}
    for key in ("before", "after"):
        external = {}
        for row in archive["new"]:
            z = row["z"]
            name = row["line"]
            pred = rows[str(z)][key]["omega"][int(name == "w")] * HARTREE_EV
            external.setdefault(f"{z}_{name}", []).append(pred - row["target"])
        by_line = np.mean([np.mean(abs(np.array(v))) for v in external.values()])
        results[key] = dict(records_eV=external, mae_eV=by_line)
    return results


def run(root):
    src = sources()
    loads = [os.getloadavg()[0]]
    rows = {}
    for z in (18, 22, 26):
        f = json.loads((root / f"ci{z}.json").read_bytes())
        if f["result"]["z"] != z or f["sources"] != qed_ci.sources():
            raise ValueError("CI source mismatch")
        rows[str(z)] = f["result"]
    diagrams = [calc(relativistic, args) for args in VP_RUNS]
    nonrel = [calc(expansion, args) for args in NR_RUNS]
    for d in diagrams:
        d["point_expansion"] = matched(d, nonrel[0]["result"])
    if sources() != src:
        raise RuntimeError("source drift")
    loads.append(os.getloadavg()[0])
    return dict(
        sources=src,
        ci=rows,
        external=score(rows),
        vp=diagrams,
        nr=nonrel,
        loads=loads,
        affinity=sorted(os.sched_getaffinity(0)),
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, default=HERE / "qed.json")
    a = p.parse_args()
    data = run(a.root)
    a.out.write_text(json.dumps(data, allow_nan=False) + "\n")
