"""Independent Cu K transfer to an APS 13-ID-E raw transmission scan."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import scipy
from scipy.interpolate import LSQUnivariateSpline

from scripts import excited_cu_score as protocol

HYPER_XAS = Path.home() / "code/hyper-xas"
XDI = "xas-database/xaslib/89_Cu_Foil_rt_2016Foils_13IDE_01.xdi"
REDUCER = "webapp/xasnorm.py"
PREDICTIONS = Path(__file__).resolve().parents[1] / "docs/cu_k_solid/predictions.csv"
SHA256 = {
    XDI: "d99483b3550716f4f0ca0b4a3ccaa7412d2fe10bf40e70535d48e62ecde16019",
    REDUCER: "6d5f24b72e537514db12e37082ef719123fe68c59996efd1c1c96078bb332c3b",
    "predictions.csv": "d50027b3322704df18c6aa19db80c2e370e3abe814d9ffa094da39272419b352",
    "feff/results.npz": "5568546ff49393f3ddabd87f79f1d467b41ad1340617af51ff99998db2c0945b",
}
FEFF = "feff6_scf_debye"


def _verified(path, key):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256[key]:
        raise ValueError(f"changed input: {key}")
    return data


def transmission(data):
    """Read the fixed XDI channel order without sign or amplitude selection."""
    metadata = {}
    for line in data.decode().splitlines():
        if line.startswith("#") and ":" in line:
            name, value = line[1:].split(":", 1)
            metadata[name.strip()] = value.strip()
    expected = {
        "Column.1": "energy eV",
        "Column.2": "itrans",
        "Column.3": "i0",
        "Element.symbol": "Cu",
        "Element.edge": "K",
        "Sample.temperature": "room temperature",
        "Facility.Name": "APS",
        "Beamline.Name": "13-ID-E",
        "ScanParameters.E0": "8979.000",
    }
    if not expected.items() <= metadata.items():
        raise ValueError("unexpected APS XDI metadata or channel order")
    table = np.loadtxt(io.BytesIO(data), ndmin=2)
    if (
        table.shape[1] != 3
        or len(table) < 12
        or not np.isfinite(table).all()
        or not np.all(np.diff(table[:, 0]) > 0)
        or not np.all(table[:, 1:] > 0)
    ):
        raise ValueError("need increasing energy and finite positive intensities")
    energy, itrans, i0 = table.T
    mu = np.log(i0 / itrans)
    e0 = float(metadata["ScanParameters.E0"])
    if not energy[0] < e0 < energy[-1] or np.median(mu[energy > e0]) <= np.median(
        mu[energy < e0]
    ):
        raise ValueError("expected a positive transmission absorption edge")
    return energy, mu, e0


def reduce_scan(reducer, energy, mu, e0):
    """Use HyperXAS defaults and reject its fallback normalization or background."""
    edge = np.flatnonzero(energy == e0)
    if edge.size != 1:
        raise ValueError("expected E0 at a measured energy")
    pe = reducer.pre_edge(energy, mu, e0=e0)
    if not pe or pe["e0"] != e0:
        raise ValueError("invalid pre-edge fit")
    step = pe["edge_step"]
    extrapolated = (pe["post_line"] - pe["pre_line"])[edge[0]]
    if not (
        np.isfinite(step)
        and step == extrapolated
        and step >= 0.05 * np.ptp(mu)
        and step > 0
    ):
        raise ValueError("invalid or substituted edge step")
    bg = reducer.background(energy, mu, e0, step, rbkg=1.0)
    if not bg or bg["e0"] != e0 or bg["edge_step"] != step:
        raise ValueError("changed edge step during background subtraction")
    above = energy > e0 + 1e-3
    k = np.sqrt(0.2624682843 * (energy[above] - e0))
    knots = max(2, int(2.0 * (k[-1] - k[0]) / np.pi) + 1)
    interior = np.linspace(k[0], k[-1], knots + 2)[1:-1]
    # The companion code catches spline failures and substitutes a polynomial.
    # Require equality to an explicit, uncaught cubic spline calculation.
    spline = LSQUnivariateSpline(k, mu[above], interior, k=3)(k)
    weighted = ((mu[above] - spline) / step) * k**2
    if (
        not np.array_equal(bg["k"], k)
        or not np.array_equal(bg["mu0"][above], spline)
        or not np.array_equal(bg["chik"], weighted)
    ):
        raise ValueError("background or weighting differs from the cubic spline")
    return protocol.on_grid(k, weighted), {
        "e0_eV": e0,
        "edge_step": step,
        "interior_knots": knots,
        "spline_verified": True,
        "n_above": len(k),
        "k_domain_inv_A": [float(k[0]), float(k[-1])],
    }


def models(predictions, feff_npz):
    rows = np.genfromtxt(
        io.BytesIO(_verified(predictions, "predictions.csv")), names=True, delimiter=","
    )
    rows = rows[rows["T_K"] == 293]
    np.testing.assert_array_equal(rows["k_inv_A"], protocol.GRID)
    with np.load(
        io.BytesIO(_verified(feff_npz, "feff/results.npz")), allow_pickle=False
    ) as f:
        np.testing.assert_array_equal(f["grid"], protocol.GRID)
        return {
            "atomx_79": rows["chi_atomx_79"],
            "matched_79": rows["chi_matched_79"],
            FEFF: f[FEFF],
        }


def compare(curves, target):
    scores = {}
    for name, chi in curves.items():
        scores[name] = {
            **protocol.score(protocol.GRID, chi, target),
            "norm_ratio": float(
                np.linalg.norm(protocol.GRID**2 * chi) / np.linalg.norm(target)
            ),
        }
    ref = scores[FEFF]
    wins = {
        name: s["pearson_r"] > ref["pearson_r"] and s["R"] < ref["R"]
        for name, s in scores.items()
        if name != FEFF
    }
    return {"scores": scores, "wins_both": wins}


def run(feff_npz, hyper_xas=HYPER_XAS, predictions=PREDICTIONS):
    curves = models(predictions, feff_npz)
    energy, mu, header = transmission(_verified(hyper_xas / XDI, XDI))
    # Execute only the pinned bytes. No imports from the companion checkout
    # or generated bytecode in that checkout are required.
    reducer = ModuleType("xasnorm")
    code = compile(_verified(hyper_xas / REDUCER, REDUCER), REDUCER, "exec")
    exec(code, reducer.__dict__)
    e0 = reducer.find_e0(energy, mu)
    targets = {
        name: reduce_scan(reducer, energy, mu, edge)
        for name, edge in (("derivative", e0), ("scan_header", header))
    }
    report = {
        "input_sha256": SHA256,
        "script_sha256": protocol.sha256(Path(__file__)),
        "score_sha256": protocol.sha256(Path(protocol.__file__)),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "room_temperature_assumed_K": 293,
        "n_points": len(energy),
        "rbkg_A": 1.0,
        "primary": "derivative",
        "grid_inv_A": [3, 9, 0.1],
        "observable": "k²χ [Å⁻²], positive edge μ=ln(i0/itrans)",
    }
    for name, (target, details) in targets.items():
        report[name] = {**details, **compare(curves, target)}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feff_npz", type=Path, help="results.npz from cu_k_feff.py")
    parser.add_argument("output", type=Path)
    parser.add_argument("--hyper-xas", type=Path, default=HYPER_XAS)
    args = parser.parse_args()
    result = run(args.feff_npz, args.hyper_xas)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
