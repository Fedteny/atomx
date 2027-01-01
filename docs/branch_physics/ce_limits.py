"""Can *any* incoherent population mixture of the given EFG sites pass?

An exclusion on centroids only, not a statement about broadened maxima.
Test nonnegative feasibility without optimizing populations or reporting
a fitted concentration. Different sites must share both experiment and
electronic model. Do not mix unrestrained and valence-constrained models.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from docs.branch_physics import ce_outer, ce_structure


def feasible(energy, strength, observed):
    e, f, t = map(np.asarray, (energy, strength, observed))
    if not (
        e.ndim == 2
        and e.shape == f.shape
        and t.shape == (2,)
        and e.shape[1] == 2
        and len(e) > 0
        and all(np.isfinite(a).all() and a.min() > 0 for a in (e, f, t))
        and (e[:, 1] > e[:, 0]).all()
        and t[1] > t[0]
    ):
        raise ValueError("require positive ordered doublets with nonzero f")
    # Divide each target-frequency constraint by a positive, fixed scale.
    w = f / f.max(axis=0)
    a = np.vstack(((w * (e / t - 1.01)).T, (w * (0.99 - e / t)).T))
    lp = linprog(
        np.zeros(len(e)),
        A_ub=a,
        b_ub=np.zeros(4),
        A_eq=np.ones((1, len(e))),
        b_eq=[1.0],
    )
    if lp.status == 0:
        if not (
            lp.x.min() >= -1e-10
            and abs(lp.x.sum() - 1) < 1e-10
            and np.max(abs(((lp.x @ (f * e)) / (lp.x @ f)) / t - 1)) <= 0.01 + 1e-12
        ):
            raise ArithmeticError("invalid primal solution")
        certificate = None
    elif lp.status == 2:
        # Farkas certificate: a convex combination of rows strictly
        # positive on all sites excludes every population vector.
        dual = linprog(
            [0.0, 0.0, 0.0, 0.0, -1.0],
            A_ub=np.column_stack((-a.T, np.ones(len(e)))),
            b_ub=np.zeros(len(e)),
            A_eq=[[1.0, 1.0, 1.0, 1.0, 0.0]],
            b_eq=[1.0],
        )
        if not dual.success:
            raise ArithmeticError("missing exclusion certificate")
        q = dual.x[:4]
        margin = q @ a
        if not (q.min() >= 0 and abs(q.sum() - 1) < 1e-10 and margin.min() > 1e-10):
            raise ArithmeticError("weak infeasibility certificate")
        certificate = dict(inequality_weights=q.tolist(), site_margins=margin.tolist())
    else:
        raise ArithmeticError(lp.message)
    return dict(
        feasible=bool(lp.success),
        certificate=certificate,
        centroid_bounds_cm1=[e.min(axis=0).tolist(), e.max(axis=0).tolist()],
        targets_cm1=t.tolist(),
        ratio_bounds=[float(v(f[:, 1] / f[:, 0])) for v in (min, max)],
    )


def report():
    path = ce_outer.HERE / "ce_defect_relax.json"
    r = json.loads(path.read_bytes())
    sites = ["efg", "antisite_a", "antisite_b"]
    rows = [r["scores"][k] for k in sites]
    if any(
        (v["sample"], v["observed_cm1"]) != (rows[0]["sample"], rows[0]["observed_cm1"])
        for v in rows
    ):
        raise ValueError("different experiment")
    return dict(
        sha256={
            str(p.relative_to(ce_outer.ROOT)): ce_structure.sha(p)
            for p in (path, Path(__file__).resolve())
        },
        sites=sites,
        **feasible(
            [v["bands_cm1"] for v in rows],
            [v["oscillator_strength"] for v in rows],
            rows[0]["observed_cm1"],
        ),
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[1], report())
