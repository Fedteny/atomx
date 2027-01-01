"""Film band-area diagnostic on a fixed wave-number measure.

The specimen is shared by the digitized trace and the two original
positions. The two backgrounds are a sensitivity check, not fitted.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from docs.branch_physics import ce_structure
from scripts.experimental_sources import ce_absorbance

HERE = Path(__file__).resolve().parent
WINDOWS = ((400, 550), (300, 400))


def area(nm, signal, window, *, flat=False):
    """Signed area of a piecewise linear trace, with exact sign crossings."""
    if not (
        nm.ndim == 1
        and signal.shape == nm.shape
        and np.all(np.isfinite(nm))
        and np.all(np.isfinite(signal))
        and np.all(np.diff(nm) > 0)
        and 0 < nm[0] <= window[0] < window[1] <= nm[-1]
    ):
        raise ValueError("uncovered window or invalid trace")
    xx = 1e7 / nm[::-1]
    lo, hi = 1e7 / window[1], 1e7 / window[0]
    x = np.r_[lo, xx[(xx > lo) & (xx < hi)], hi]
    y = np.interp(x, xx, signal[::-1])
    baseline = min(y[0], y[-1]) if flat else np.interp(x, x[[0, -1]], y[[0, -1]])
    z = y - baseline
    # Include each crossing explicitly in the diagnostic negative lobe.
    i = np.flatnonzero(z[1:] * z[:-1] < 0)
    x0 = x[i] - z[i] * np.diff(x)[i] / np.diff(z)[i]
    negative = trapezoid(
        np.maximum(-np.insert(z, i + 1, 0), 0), np.insert(x, i + 1, x0)
    )
    return dict(
        window_nm=list(window),
        points=len(x) - 2,
        endpoints=y[[0, -1]].tolist(),
        raw=float(trapezoid(y, x)),
        signed=float(trapezoid(z, x)),
        negative=float(negative),
    )


def ratio(bands):
    e = bands["bands_cm1"]
    f = bands["oscillator_strength"]
    if not (
        len(e) == len(f) == 5
        and np.all(np.diff(e) > 0)
        and np.all(np.isfinite(e))
        and np.all(np.isfinite(f))
        and min(f) > 0
        and all(1e7 / hi < e[i] < 1e7 / lo for i, (lo, hi) in enumerate(WINDOWS))
        and e[2] > 1e7 / WINDOWS[1][0]
    ):
        raise ValueError("expected two separated bright groups")
    return f[1] / f[0]


def report(db):
    meta, nm, y = ce_absorbance.read(db)
    files = [
        HERE / "ce_outer_exact.json",
        HERE / "ce_ionpanel.json",
        HERE / "ce_cross9.json",
    ]
    old, panel, cross = (json.loads(p.read_bytes()) for p in files)
    row = next(r for r in panel["rows"] if r["index"] == 9)
    ref = next(r for r in old["cases"] if r["index"] == 9)
    if not (
        row["structure"] == cross["structure"]
        and row["site_sha256"] == cross["site_sha256"]
        and row["radial_sha"] == cross["radial_sha"]
        and ref["geometry"] == "film"
    ):
        raise ValueError("different specimens or gas states")
    methods = {"independent": ref["rows"][0], "joint": row["variants"][0]}
    for v in cross["variants"]:
        methods[v["basis"] + "/" + v["exterior"]["basis"]] = v
    prediction = {k: ratio(v["bands"]) for k, v in methods.items()}
    results = {}
    for label in ("chord", "lower_endpoint"):
        areas = [area(nm, y, w, flat=label != "chord") for w in WINDOWS]
        if min(x["signed"] for x in areas) <= 0:
            raise ArithmeticError("unresolved band")
        obs = areas[1]["signed"] / areas[0]["signed"]
        results[label] = dict(
            bands=areas,
            ratio=obs,
            relative={k: v / obs - 1 for k, v in prediction.items()},
        )
    inputs = [*files, ce_absorbance.TABLE, Path(__file__), Path(ce_absorbance.__file__)]
    return dict(
        sha256={
            str(p.resolve().relative_to(HERE.parents[1])): ce_structure.sha(p)
            for p in inputs
        },
        scan_id=meta["scan_id"],
        measurement=meta["id"],
        prediction=prediction,
        backgrounds=results,
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[2], report(sys.argv[1]))
