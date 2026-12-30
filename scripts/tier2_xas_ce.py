"""Frozen CeO₂ comparison of L₂,₃ white lines and M₄,₅ satellite separations."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from atomx import constants, frozen_score
from atomx.embedding import charge_transfer_multiplet, impurity
from atomx.embedding import rare_earth_ct as ct
from atomx.methods import dirac_fock

DEFAULT = Path.home() / "code/hyper-xas/xas-database/nims_raw_data"
SCANS = {
    "L3": (
        "223b6d91-901c-4a34-bc31-1bae557b2f56",
        5723.0,
        3.48,
        "74e61a3a25043e4b90b17fd72ac9bef58b6024ec6862b175a7088e62ce0aad82",
    ),
    "L2": (
        "0f975158-b624-4880-97c8-c0080426d55c",
        6164.0,
        3.80,
        "e4d82372643d738ded0be155ba2114d1fbfb6f0c88ec3dfaba68cad0827a8eb7",
    ),
}
WINDOW = frozen_score.Window(-5.0, 25.0)
GRID = np.arange(-60.0, 60.0, frozen_score.GRID_STEP)
M_REFERENCE = np.array([5.0, 4.8, 18.1])
APS = "47ad3a2dcf47c1b994f3804a80bc71c411d7bc7eff05cc3e32dea587dc0bac37"
CONFIG = "1s2 2s2 2p6 3s2 3p6 3d10 4s2 4p6 4d10 4f1 5s2 5p6"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_edge(root, edge):
    if edge == "APS":
        path = root.parent / "xaslib/Ce_271_CeO2.xdi"
        if digest(path) != APS:
            raise ValueError("APS scan changed")
        x, i0, itrans = np.loadtxt(path).T
        if np.any(i0 <= 0) or np.any(itrans <= 0):
            raise ValueError("nonpositive transmission")
        return preprocess(
            x, np.log(i0 / itrans), "L3", str(path.relative_to(root.parent)), APS
        )
    record, _, _, expected = SCANS[edge]
    path = root / record / f"Ce-{edge}_CeO2_Si111_100ms_181107.txt"
    if digest(path) != expected:
        raise ValueError(f"{edge} scan changed")
    return preprocess(*np.loadtxt(path).T, edge, str(path.relative_to(root)), expected)


def preprocess(energy, mu, edge, filename, expected):
    _, e0, width, _ = SCANS[edge]
    x = energy - e0
    # The L2 export repeats its far endpoint (6706.211441 eV).
    # Only require strict monotonicity over the declared backgrounds and white line.
    selected = (x >= -60) & (x <= 80)
    x, mu = x[selected], mu[selected]
    if not np.isfinite([x, mu]).all() or not np.all(np.diff(x) > 0):
        raise ValueError("invalid scan")
    pre = (x >= -60) & (x <= -30)
    post = (x >= 50) & (x <= 80)
    if pre.sum() < 3 or post.sum() < 3:
        raise ValueError("insufficient sampling of edge backgrounds")
    poly = np.polyfit(x[pre], mu[pre], 1)
    base = mu - np.polyval(poly, x)
    jump = base[post].mean()
    if not np.isfinite(jump) or jump <= 0:
        raise ValueError("invalid edge step")
    y = base / jump - (0.5 + np.arctan(2 * x / width) / np.pi)
    info = dict(
        file=filename,
        sha256=expected,
        pre_points=int(pre.sum()),
        post_points=int(post.sum()),
        pre=poly.tolist(),
        jump=jump,
        anchor_eV=e0,
        fwhm_eV=width,
    )
    return x, y, info


def doublet(grid, y):
    """Diagnostic only. Report missing doublets explicitly."""
    peaks, info = find_peaks(
        y, prominence=0.05 * np.ptp(y), distance=2 / frozen_score.GRID_STEP
    )
    if len(peaks) < 2:
        return None
    i, j = peaks[np.argsort(info["prominences"])[-2:]]
    return sorted([float(grid[i]), float(grid[j])])


def relative_offset(lines):
    """Diagnostic only, comparing experimental doublets without any shift."""
    p, q = (lines[k]["measured_peaks_eV"] for k in ("L3", "APS"))
    if p is None or q is None:
        return None
    diff = np.subtract(q, p)
    common = (np.all(diff > 1) or np.all(diff < -1)) and np.ptp(diff) <= 0.25
    return dict(APS_minus_SPring8_eV=diff.tolist(), common_offset=bool(common))


def white_lines(model, scans):
    """Determine the common energy offset on L3 alone. L2 is a transfer test."""
    measured = {}
    curves = {}
    for edge in ("L3", "L2", "APS"):
        x, wl, _ = scans[edge]
        if edge != "APS":
            theory = ct.l_absorption(model, GRID, SCANS[edge][2], edge)
            curves[edge + "_theory"] = theory
        else:
            theory = curves["L3_theory"]
        if edge == "L3":
            fit = frozen_score.frozen_score(x, wl, GRID, theory, WINDOW)
            shift = fit["shift_eV"]
        grid = np.arange(WINDOW.lo, WINDOW.hi, frozen_score.GRID_STEP)
        target = np.interp(grid, x, wl)
        prediction = np.interp(
            grid, GRID + shift, frozen_score.gaussian(GRID, theory, 0.2)
        )
        r = float(np.corrcoef(target, prediction)[0, 1])
        if not np.isfinite(r):
            raise ValueError("undefined correlation")
        if edge == "L3" and round(r, 4) != fit["pearson_r"]:
            raise ArithmeticError("L3 replay disagrees with frozen_score")
        peaks_x = doublet(grid, target)
        peaks_t = doublet(grid, prediction)
        measured[edge] = dict(
            pearson_r=r,
            passed=r >= 0.8,
            upgrade=r < 0.75,
            predicted_peaks_eV=peaks_t,
            measured_peaks_eV=peaks_x,
            predicted_gap_eV=None if peaks_t is None else peaks_t[1] - peaks_t[0],
            measured_gap_eV=None if peaks_x is None else peaks_x[1] - peaks_x[0],
        )
    return dict(n_f=ct.occupation(model), shift_eV=shift, **measured), curves


def core_splitting(ns):
    solver = dirac_fock.DFSolver.from_configuration(
        58, CONFIG, ns=ns, ks=9, r_max=40, nuclear="point", starting_potential="tfda"
    )
    result = solver.solve(tol=1e-8, max_iter=200, mode="orbital")
    if not result.converged:
        raise ArithmeticError("Ce3+ DF convergence failure")
    eps = result.orbital_energies
    return float((eps["3d5/2"] - eps["3d3/2"]) * constants.HARTREE_EV)


def run(root):
    scans = {edge: read_edge(root, edge) for edge in (*SCANS, "APS")}
    model = ct.CeTransfer()
    arrays = dict(energy_eV=GRID)
    lines = {}
    for name, variant in [
        ("full", model),
        ("no_hopping", replace(model, hybridization=0)),
        ("free_5d", replace(model, u_fd=0, u_dc=0)),
    ]:
        lines[name], curves = white_lines(variant, scans)
        arrays.update({name + "_" + k: v for k, v in curves.items()})
    split = core_splitting(80)
    refined = core_splitting(100)
    energy, amplitude = ct.m_sticks(model, split)
    arrays.update(M_energy_eV=energy, M_amplitude=amplitude)
    intensity = abs(amplitude) ** 2
    order = np.argsort(intensity, axis=1)[:, -2:]
    pair = np.take_along_axis(energy, order[:, ::-1], axis=1)
    gaps = np.r_[pair[:, 1] - pair[:, 0], pair[1, 0] - pair[0, 0]]
    err = abs(gaps - M_REFERENCE)
    closure = float(abs(intensity.sum() - 2 * (1 - ct.occupation(model) / ct.NF)))
    if closure >= 1e-10:
        raise ArithmeticError("M4,5 closure failure")
    sources = [
        __file__,
        ct.__file__,
        charge_transfer_multiplet.__file__,
        impurity.__file__,
        dirac_fock.__file__,
        constants.__file__,
        frozen_score.__file__,
    ]
    m_pass = bool(np.all(err <= 1.0))
    report = dict(
        model=asdict(model),
        scans={k: v[2] for k, v in scans.items()},
        lines=lines,
        diagnostic=relative_offset(lines["full"]),
        M=dict(
            reference_eV=M_REFERENCE.tolist(),
            gaps_eV=gaps.tolist(),
            errors_eV=err.tolist(),
            strongest_two_weights=np.take_along_axis(
                intensity, order[:, ::-1], axis=1
            ).tolist(),
            passed=m_pass,
            closure_error=closure,
            DF_split_ns80_eV=split,
            DF_split_ns100_eV=refined,
            DF_config=CONFIG,
        ),
        source_sha256={Path(f).name: digest(f) for f in sources},
        primary_passed=all(lines["full"][edge]["passed"] for edge in SCANS) and m_pass,
        passed=all(lines["full"][edge]["passed"] for edge in scans) and m_pass,
    )
    return report, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="path for JSON metrics")
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--theory", type=Path, help="optional NPZ for theory only")
    args = parser.parse_args()
    report, arrays = run(args.root)
    if args.theory:
        np.savez_compressed(args.theory, **arrays)
    text = json.dumps(report, indent=2, allow_nan=False)
    args.output.write_text(text + "\n")
    print(text)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
