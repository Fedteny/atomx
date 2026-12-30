"""Out-of-sample Cu K test on XASLIB 92, Matt Newville, APS 13-ID-C, CC0.

The room-temperature foil is scored on two fixed energy references.
Use the original APS reduction for the primary calculation. Independently
check its background with a B-spline design matrix and centered regression.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import scipy
from scipy.interpolate import BSpline

from scripts import cu_k_aps as aps
from scripts import excited_cu_score as foil
from scripts import tier2_cu_report as report

HERE = Path(__file__).resolve().parents[1] / "docs/spectra_tier2/transfer"
XDI = HERE / "cu_metal_rt.xdi"
XDI_SHA = "17b7076f1c3b5eccfa76dc6a7b3d26ea1fd388fa27f621a058779f70b71351d6"
TABLES = {
    "atomx": (
        "dispersion/tf32.csv",
        "combined",
        "04b970f704f99656f1aa4d50246c46c33280f508941322a5b4d1cc483cf04ff3",
    ),
    "previous": (
        "reciprocal/ten.csv",
        "bent",
        "ad1aec4b179ddc156b553fdff0c232f4e4760fc3c87437f00cd705bca63229b6",
    ),
    "feff": (
        "exafs/six_temperatures.csv",
        "chi_feff",
        "118634ce46959cb649560e60afb175bde7d9754f242f7a0fbd59f11837e4a3f9",
    ),
}
EDGES = {"derivative": 8980.5, "scan_header": 8980.0}


def checked(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"changed input: {path.name}")
    return raw


def transmission(data):
    """XDI 92 has a different column order from XDI 89 and an extra μ column."""
    lines = data.decode("ascii").splitlines()
    meta = {}
    for line in lines:
        if line.startswith("#") and ":" in line:
            name, value = line[1:].split(":", 1)
            meta[name.strip()] = value.strip()
    expected = {
        "Facility.name": "APS",
        "Beamline.name": "13-ID-C",
        "Element.symbol": "Cu",
        "Element.edge": "K",
        "Scan.start_time": "2001-06-26T22:27:31",
        "Scan.edge_energy": "8980.0",
        "Sample.prep": "Cu metal foil",
        "Column.1": "energy eV",
        "Column.2": "i0",
        "Column.3": "itrans",
        "Column.4": "mutrans",
    }
    if (
        not expected.items() <= meta.items()
        or "# Cu foil Room Temperature" not in lines
    ):
        raise ValueError("unexpected metadata or channel order in XASLIB 92")
    raw = np.loadtxt(io.BytesIO(data), ndmin=2)
    if raw.shape != (408, 4) or not np.isfinite(raw).all():
        raise ValueError("invalid XDI table")
    energy, i0, itrans, transmitted = raw.T
    if (np.diff(energy) <= 0).any() or (raw[:, 1:3] <= 0).any():
        raise ValueError("expected ascending energy and positive channels")
    mu = np.log(i0 / itrans)
    error = float(np.max(abs(mu - transmitted)))
    if error > 1e-9:
        raise ValueError("channel log-ratio disagrees with transmitted absorption")
    header = float(meta["Scan.edge_energy"])
    if (
        header not in energy
        or not energy[0] < header < energy[-1]
        or (np.median(mu[energy > header]) <= np.median(mu[energy < header]))
    ):
        raise ValueError("invalid edge position or sign")
    return energy, mu, header, error


def independent(energy, mu, e0):
    """Audit the fixed HyperXAS fits without using its polyfit or FITPACK solver."""
    d = energy - e0
    pre = (d >= -150) & (d <= -max(5, -0.05 * d[0]))
    post = d >= max(20, 0.06 * d[-1])
    if e0 not in energy or pre.sum() < 2 or post.sum() < 3:
        raise ValueError("unsupported reference energy or insufficient fit range")

    def at_zero(mask, degree):
        design = np.vander(d[mask], degree + 1, increasing=True)
        fit, _, rank, _ = np.linalg.lstsq(design, mu[mask], rcond=None)
        if rank != degree + 1:
            raise ValueError("rank-deficient normalization")
        return fit[0]

    step = at_zero(post, 2) - at_zero(pre, 1)
    if step <= 0 or step < 0.05 * np.ptp(mu):
        raise ValueError("invalid edge step")
    above = d > 1e-3
    k = np.sqrt(0.2624682843 * d[above])
    knots = max(2, int(2 * np.ptp(k) / np.pi) + 1)
    grid = np.linspace(k[0], k[-1], knots + 2)
    basis = BSpline.design_matrix(k, np.pad(grid, 3, mode="edge"), 3).toarray()
    coef, _, rank, _ = np.linalg.lstsq(basis, mu[above], rcond=None)
    if rank != basis.shape[1]:
        raise ValueError("rank-deficient background")
    target = foil.on_grid(k, k**2 * (mu[above] - basis @ coef) / step)
    return target, float(step)


def predictions():
    models = {}
    for key, (name, col, digest) in TABLES.items():
        data = checked(HERE.parent / name, digest)
        rows = np.genfromtxt(io.BytesIO(data), delimiter=",", names=True)
        rows = rows[rows["T_K"] == 293]
        np.testing.assert_array_equal(rows[rows.dtype.names[1]], foil.GRID)
        if not np.isfinite(rows[col]).all():
            raise ValueError("nonfinite prediction")
        models[key] = rows[col]
    return models


def compare(models, target):
    high = foil.GRID >= 7
    if np.ptp(target[high]) == 0:
        raise ValueError("constant high-k measurement")
    scores = {}
    for name, chi in models.items():
        z = foil.GRID**2 * chi
        if np.ptp(z[high]) == 0:
            raise ValueError("constant high-k prediction")
        scores[name] = {
            **report.scores(chi, target),
            "high_pearson_r": float(np.corrcoef(z[high], target[high])[0, 1]),
        }
    gates = {}
    for name in ("previous", "feff"):
        a, b = scores["atomx"], scores[name]
        gates[name] = {}
        for prefix, window in (("", "full"), ("high_", "high")):
            r, err, amp = (prefix + k for k in ("pearson_r", "R", "amplitude"))
            gates[name][window] = dict(
                both=a[r] > b[r] and a[err] < b[err],
                amplitude=abs(a[amp] - 1) < abs(b[amp] - 1),
            )
    return {"scores": scores, "gates": gates}


def run(hyper_xas=aps.HYPER_XAS):
    energy, mu, header, error = transmission(checked(XDI, XDI_SHA))
    # Execute only bytes pinned by the prior APS comparison.
    reducer = ModuleType("xasnorm")
    exec(
        compile(
            aps._verified(hyper_xas / aps.REDUCER, aps.REDUCER), aps.REDUCER, "exec"
        ),
        reducer.__dict__,
    )
    edges = dict(derivative=float(reducer.find_e0(energy, mu)), scan_header=header)
    if edges != EDGES:
        raise ValueError("energy reference changed")
    fits = {}
    targets = {}
    for key, e0 in edges.items():
        target, fit = aps.reduce_scan(reducer, energy, mu, e0)
        control, step = independent(energy, mu, e0)
        checks = dict(
            max_abs_k2chi=float(np.max(abs(target - control))),
            abs_edge_step=abs(fit["edge_step"] - step),
        )
        if not all(err < 1e-9 for err in checks.values()):
            raise ArithmeticError("independent reduction disagrees")
        fits[key] = dict(**fit, independent=checks)
        targets[key] = target
    models = predictions()
    results = {key: {**fits[key], **compare(models, targets[key])} for key in edges}
    return dict(
        xaslib=92,
        input_sha256={
            XDI.name: XDI_SHA,
            aps.REDUCER: aps.SHA256[aps.REDUCER],
            **{name: sha for name, _, sha in TABLES.values()},
        },
        sources={
            p.name: foil.sha256(p)
            for p in (
                Path(__file__),
                HERE / "protocol.md",
                *(Path(m.__file__) for m in (aps, foil, report)),
            )
        },
        numpy=np.__version__,
        scipy=scipy.__version__,
        n_points=len(energy),
        energy_eV=[float(energy[0]), float(energy[-1])],
        max_abs_mutrans=error,
        assumed_K=293,
        primary="derivative",
        rbkg_A=1.0,
        windows_inv_A=[[3, 9, 61], [7, 9, 21]],
        results=results,
        robust={
            name: all(
                case["gates"][name][window]["both"]
                for case in results.values()
                for window in ("full", "high")
            )
            for name in ("previous", "feff")
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hyper-xas", type=Path, default=aps.HYPER_XAS)
    args = parser.parse_args()
    result = run(args.hyper_xas)
    with args.output.open("x") as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["robust"])
    if not all(result["robust"].values()):
        raise SystemExit(1)
