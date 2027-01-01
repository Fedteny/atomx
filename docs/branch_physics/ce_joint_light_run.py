"""CeO16 absorption for the 187th electron, at fixed ions and attachment frame.

The optical derivative belongs to the 186-electron DF-RHF host together
with its 152 induced dipoles. No derivatives of GW, attachment projection,
empirical profiles or fitted energy corrections enter the calculation.
"""

import json
import os
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import (
    ce_joint_light,
    ce_joint_light_frame,
    ce_light,
    ce_light_frame,
    ce_light_run,
    ce_outer,
    ce_samples,
    ce_structure,
)


def identity():
    parent = ce_joint_light_frame.identity()
    inputs = ce_light_run.identity()["sha256"]
    for f in (
        __file__,
        ce_joint_light.__file__,
        ce_light.__file__,
        ce_samples.__file__,
    ):
        p = Path(f).resolve()
        inputs[str(p.relative_to(ce_outer.ROOT))] = ce_structure.sha(p)
    return dict(frame=parent, sha256=inputs)


def cooling(prediction):
    """Reweight all seven doublets. Windows and oscillator strengths stay fixed."""
    d = prediction["thermal"]
    check = ce_samples.cooling(dict(prediction=prediction))
    p = np.asarray(check["cold"]["population"])
    lines = np.asarray(d["lines_cm1"])
    models = {}
    for label, v in d["models"].items():
        t = ce_samples.thermal(dict(d, models=dict(dynamic=v)), 77.0)
        f = np.asarray(v["f"])
        total = p @ f
        models[label] = dict(
            f=v["f"],
            total=total.tolist(),
            ratio=float(total[1] / total[0]),
            centroid_cm1=((p @ (f * lines)) / total).tolist(),
            windows=t["area"],
            window_ratio=t["ratio"],
        )
    return dict(
        temperature_K=77.0,
        population=p.tolist(),
        lines_cm1=d["lines_cm1"],
        initial_cm1=d["initial_cm1"],
        models=models,
    ), check


def run(key, db, folder):
    start, cpu, load = perf_counter(), os.times(), [os.getloadavg()[0]]
    source = identity()
    record = json.loads((folder / (key + ".json")).read_bytes())
    path = folder / (key + ".npz")
    if not (
        source["frame"] == record["source"]
        and record["key"] == key
        and record["index"] == ce_joint_light_frame.CASES[key]
        and ce_light_frame.digest(path) == record["frame_sha"]
    ):
        raise ValueError("changed stationary frame")
    with np.load(path) as f:
        data = dict(f)
    t = perf_counter()
    print("input", key, t - start, flush=True)
    diag, inc = data["diag"], data["increment"]
    w = ce_light_run.frequencies(diag, inc, True)
    terms, checks = ce_joint_light.driven(data, w)
    response = perf_counter() - t
    load.append(os.getloadavg()[0])
    prediction = ce_light_run.amplitudes(diag, inc, terms)
    prediction["cold"], contrast = cooling(prediction)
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
        raise ArithmeticError("different attachment doublets")
    print(key, prediction["ratio"], contrast, flush=True)
    experiment = ce_light_run.score(record["structure"]["geometry"], prediction, db)
    if source != identity():
        raise RuntimeError("changed excitation source")
    return dict(
        sha256=source["sha256"],
        frame=record,
        checks=checks,
        term_order=ce_light_run.TERMS,
        tensors=terms.tolist(),
        diagonal=diag.tolist(),
        increment=inc.tolist(),
        prediction=prediction,
        cooling=contrast,
        experiment=experiment,
        response_s=response,
        wall_s=perf_counter() - start,
        cpu_s=sum(os.times()[:4]) - sum(cpu[:4]),
        load=load,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    k = sys.argv[1]
    dest = Path(sys.argv[3])
    ce_structure.dump(dest / (k + "_optics.json"), run(k, Path(sys.argv[2]), dest))
