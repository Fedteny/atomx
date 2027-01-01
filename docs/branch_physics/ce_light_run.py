"""Driven TDHF vertex on stationary Ce:YAG doublets.

Run ce_light_frame, then this module with case, database and frame directory.
Only the intensity changes. A signed absorbance area ratio is a proxy for
the unpolarized oscillator ratio, not an absolute strength calibration.
"""

from __future__ import annotations

import json
import os
import resource
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from atomx.constants import BOLTZMANN_EV, HARTREE_CM1, HARTREE_EV
from docs.branch_physics import (
    ce_grid128,
    ce_light,
    ce_light_frame,
    ce_modes,
    ce_outer,
    ce_structure,
    ce_survey,
    ce_weight,
)
from scripts.experimental_sources import ce_efg, ce_film

HERE = ce_light_frame.HERE
TERMS = ["bare", "exterior", "hartree", "exchange", "reaction"]


def identity():
    parent = json.loads(json.dumps(ce_light_frame.identity()))
    inputs = json.loads((HERE / "ce_weight.json").read_bytes())["sha256"]
    sha = {}
    for f in (
        __file__,
        ce_light.__file__,
        ce_film.__file__,
        ce_efg.__file__,
        ce_efg.FACTS,
        ce_film.FACTS,
        HERE / "ce_weight.json",
        *(ce_outer.ROOT / p for p in inputs),
    ):
        path = Path(f).resolve()
        sha[str(path.relative_to(ce_outer.ROOT))] = ce_structure.sha(path)
    if not inputs.items() <= sha.items():
        raise ValueError("changed area inputs")
    return dict(frame=parent, sha256=sha)


def frequencies(diag, increment, thermal):
    e = np.linalg.eigvalsh(ce_survey._lift(increment) + np.diag(diag))
    initial = e[:14:2] if thermal else e[:1]
    return np.r_[0.0, (e[None, 14:18:2] - initial[:, None]).ravel()]


def _strengths(e, u, static, dynamic, start):
    gram = []
    pol = []
    osc = {k: [] for k in ("bare", "exterior_only", "static", "dynamic")}
    initial = slice(start, start + 2)
    for b in range(2):
        final = slice(14 + 2 * b, 16 + 2 * b)
        omega = e[final, None] - e[None, initial]
        # Sum both final partners and average the occupied pair; three axes.
        dipole = ce_survey._spin_map(dynamic[b])
        v = (u[:, final].conj().T @ dipole @ u[:, initial]) * np.sqrt(omega / 3)
        fixed = (u[:, final].conj().T @ static @ u[:, initial]) * np.sqrt(omega / 3)
        a = v.reshape(len(v), -1)
        gram.append((a.conj() @ a.T).real.tolist())
        pol.append(np.sum(abs(v.sum(axis=0)) ** 2, axis=(1, 2)).tolist())
        for key, leg in zip(
            osc,
            (v[0], v[:2].sum(axis=0), fixed, v.sum(axis=0)),
            strict=True,
        ):
            osc[key].append(float(np.sum(abs(leg) ** 2)))
    if not np.allclose(osc["dynamic"], np.sum(gram, axis=(1, 2)), atol=1e-12, rtol=0):
        raise ArithmeticError("lost interference")
    return dict(
        bands_cm1=((e[14:18:2] - e[start]) * HARTREE_CM1).tolist(),
        f=osc,
        ratio={k: v[1] / v[0] for k, v in osc.items()},
        dynamic_gram=gram,
        dynamic_axes=pol,
    )


def _thermal(e, rows):
    """295 K is a lattice-reference diagnostic for a room-temperature film.

    Prepare only the 4f manifold. Its Kramers degeneracies cancel. Average
    strengths after summing amplitudes within each initial state. No fitted
    profile. Include sticks in the same wavelength windows as the measurement.
    """
    if len(rows) != 7 or (e[18] - e[12]) * HARTREE_CM1 <= 1e7 / 300:
        raise ArithmeticError("incomplete film branches")
    temperature = 295.0
    split = e[:14:2] - e[0]
    population = np.exp(-split * HARTREE_EV / (temperature * BOLTZMANN_EV))
    population /= population.sum()
    lines = np.array([x["bands_cm1"] for x in rows])
    nm = 1.0e7 / lines
    if not np.all((nm > 0) & np.isfinite(nm)):
        raise ArithmeticError("invalid transition")
    models = {}
    for name in rows[0]["f"]:
        f = np.array([row["f"][name] for row in rows])
        weighted = population[:, None] * f
        total = weighted.sum(axis=0)
        centroid = (weighted * lines).sum(axis=0) / total
        windows = [
            float(weighted[(lo <= nm) & (nm < hi)].sum())
            for lo, hi in ce_weight.WINDOWS
        ]
        models[name] = dict(
            f=f.tolist(),
            total=total.tolist(),
            centroid_cm1=centroid.tolist(),
            ratio=float(total[1] / total[0]),
            windows=windows,
            window_ratio=windows[1] / windows[0],
        )
    return dict(
        temperature_K=temperature,
        initial_cm1=(split * HARTREE_CM1).tolist(),
        population=population.tolist(),
        lines_cm1=lines.tolist(),
        models=models,
    )


def amplitudes(diag, increment, terms):
    """Do not symmetrize the time-ordered vertex or square legs separately."""
    if terms.shape not in ((3, 5, 3, 12, 12), (15, 5, 3, 12, 12)) or not (
        np.isrealobj(terms)
        and np.isfinite(terms).all()
        and np.allclose(terms[:, 0], terms[0, 0], rtol=0, atol=1e-12)
        and np.allclose(terms[0], terms[0].swapaxes(-1, -2), rtol=0, atol=1e-10)
    ):
        raise ValueError("invalid optical tensor")
    h = ce_survey._lift(increment)
    bare = ce_grid128._bands(diag[[0, 6, 14, 18]], h, ce_survey._lift(terms[0, 0]))
    if not np.array_equal(diag, np.repeat(diag[[0, 6, 14, 18]], [6, 8, 4, 6])):
        raise ValueError("wrong atomic multiplets")
    e, u = np.linalg.eigh(h + np.diag(diag))
    fixed = ce_survey._lift(terms[0].sum(axis=0))
    rows = [
        _strengths(e, u, fixed, terms[i + 1 : i + 3], i)
        for i in range(0, len(terms) - 1, 2)
    ]
    if not np.allclose(
        rows[0]["f"]["bare"], bare["oscillator_strength"][:2], atol=1e-12, rtol=0
    ):
        raise ArithmeticError("Kramers normalization")
    result = rows[0]
    if len(rows) > 1:
        result["thermal"] = _thermal(e, rows)
    return result


def score(key, prediction, db):
    film = key in ("film", "film_aug")
    if not film and key != "paterek":
        raise ValueError("unregistered sample")
    observation = (ce_film if film else ce_efg).read(db)
    target = np.array([1e7 / observation[b]["nm"] for b in ("5d1", "5d2")])
    err = prediction["bands_cm1"] - target
    result = dict(
        observed_cm1=target.tolist(),
        error_cm1=err.tolist(),
        relative=(err / target).tolist(),
    )
    if film:
        areas = ce_weight.report(db)
        if areas != json.loads((HERE / "ce_weight.json").read_bytes()):
            raise ValueError("different absorbance")
        result["scan"] = areas["scan_id"]
        result["proxy"] = {
            label: dict(
                area_ratio=r["ratio"],
                relative={
                    k: v / r["ratio"] - 1
                    for k, v in {
                        **prediction["ratio"],
                        **{
                            "thermal_" + k: v["window_ratio"]
                            for k, v in prediction["thermal"]["models"].items()
                        },
                    }.items()
                },
            )
            for label, r in areas["backgrounds"].items()
        }
    return result


def driven(data, w):
    lines = [ce_light.Sector(data["labels"], data["gaps"], k) for k in range(4)]
    ids = ce_light.axes(lines, data["dipole"])

    def gram(line):
        t = line.columns(data["ov"])
        return t.T @ t

    def one(axis):
        line = lines[ids[axis]]
        plus, minus = ce_light.blocks(line, lines, direct, data["oo"], data["vv"])
        im = ce_light.inverse(minus)
        del minus
        fo = line.columns(data["fo"])
        drive = line.columns(data["dipole"])[axis]
        u = np.tile(ce_modes._AXES[axis], len(fo) // 3)
        rows = []
        for freq in w:
            z, m, p, external = ce_light.solve(
                plus,
                im,
                fo,
                drive,
                u,
                data["hessian"],
                freq,
                ce_light.inverse_mass(float(data["cell"])),
            )
            full = np.zeros((2, *data["gaps"].shape))
            full.reshape(2, -1)[:, line.indices] = z, m
            terms, report = ce_light.check(data, axis, freq, *full, p, external)
            rows.append((terms, report))
            print(axis, freq, max(report["residual"]), flush=True)
        return rows

    with ThreadPoolExecutor(4) as pool:
        direct = list(pool.map(gram, lines))
        rows = list(pool.map(one, range(3)))
    terms = np.array([[q[0] for q in axis] for axis in rows]).transpose(1, 2, 0, 3, 4)
    return terms, dict(
        sizes=[len(lin.gap) for lin in lines],
        irreps=ids,
        omega_Ha=w.tolist(),
        axes=[[q[1] for q in axis] for axis in rows],
    )


def run(key, db, folder):
    start, cpu = perf_counter(), os.times()
    load = [os.getloadavg()[0]]
    source = identity()
    record = json.loads((folder / (key + ".json")).read_bytes())
    path = folder / (key + ".npz")
    if not (
        record["source"] == source["frame"]
        and record["key"] == key
        and ce_light_frame.digest(path) == record["frame_sha"]
    ):
        raise ValueError("inconsistent frame")
    with np.load(path) as f:
        data = dict(f)
    t = perf_counter()
    w = frequencies(data["diag"], data["increment"], key in ("film", "film_aug"))
    terms, checks = driven(data, w)
    response = perf_counter() - t
    prediction = amplitudes(data["diag"], data["increment"], terms)
    print(key, prediction["ratio"], flush=True)
    if not (
        np.allclose(
            prediction["bands_cm1"], record["bands"]["bands_cm1"][:2], atol=1e-7, rtol=0
        )
        and np.allclose(
            prediction["f"]["bare"],
            record["bands"]["oscillator_strength"][:2],
            atol=1e-10,
            rtol=0,
        )
    ):
        raise ArithmeticError("changed doublets")
    experiment = score(key, prediction, db)
    if source != identity():
        raise RuntimeError("changed optical inputs")
    load.append(os.getloadavg()[0])
    return dict(
        sha256=source["sha256"],
        frame=record,
        checks=checks,
        term_order=TERMS,
        tensors=terms.tolist(),
        diagonal=data["diag"].tolist(),
        increment=data["increment"].tolist(),
        prediction=prediction,
        experiment=experiment,
        response_s=response,
        wall_s=perf_counter() - start,
        cpu_s=sum(os.times()[:4]) - sum(cpu[:4]),
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        load=load,
    )


if __name__ == "__main__":
    k = sys.argv[1]
    dest = Path(sys.argv[3])
    ce_structure.dump(dest / (k + "_optics.json"), run(k, Path(sys.argv[2]), dest))
