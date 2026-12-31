"""Point-nucleus 1s² covariant vertex benchmark and external diagnostic."""

import hashlib
import json
import os
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from atomx.constants import ALPHA, HARTREE_EV
from atomx.properties.transitions import screened_vertex as free
from atomx.properties.transitions import vertex_green as bound
from docs.nist_dynamics import qed

HERE = Path(__file__).resolve()
# JETP 83, 39 (1996), table II. Irreducible PWR, one- and two-reference
# contributions (Hartree). Last column from physics/9707009, point F.
OLD = {
    40: (-0.03524, -0.01688, -0.00015, -1.2115),
    60: (-0.08886, -0.02585, -0.00119, -1.0692),
    80: (-0.19882, -0.03843, -0.00523, -1.1014),
    92: (-0.32095, -0.04990, -0.01091, -1.2062),
}
# Two-electron ground energy from radiative recombination differences.
# physics/9707009 tables 1-3 and PRL 92, 203004, all eV.
# Z -> observed, uncertainty, external theory, F(point), F(shell).
RR = {
    32: (562.5, 1.6, 562.02, -1.3448, -1.3446),
    54: (1027.2, 3.5, 1028.16, -1.0907, -1.0898),
    66: (1341.6, 4.3, 1336.58, -1.0625, -1.0603),
    74: (1568.0, 15.0, 1573.92, -1.0752, -1.0712),
    83: (1876.0, 14.0, 1881.50, -1.1205, -1.1124),
    92: (2248.0, 9.0, 2245.92, -1.2062, -1.1878),
}
CHARGES = sorted(set(RR) | set(OLD))
GRID = ((32, 800, 6, 8, 16), (52, 1300, 9, 12, 32))
EXTRA = (64, 1850, 12, 15, 32)
HIGH = ((52, 1000, 6, 32, 128), (64, 1420, 8, 36, 128), (64, 1850, 9, 40, 128))


def run(job):
    z, (order, n, q, lmax, upper) = job
    t = time.perf_counter()
    m = bound.many_potential_1s2(z, points=n, order=q, lmax=lmax, upper=upper)
    f = free.screened_vertex_1s2(z, order)
    return dict(
        bound=m,
        free=f,
        seconds=time.perf_counter() - t,
        process_peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def combined(row):
    b, f = row["bound"], row["free"]
    if b["z"] != f["z"]:
        raise ValueError("mismatched nuclear fields")
    return f["free_sum_eV"] + f["double_pole_eV"] + b["many_eV"]


def analyze(rows):
    out = {}
    for z, series in zip(CHARGES, rows, strict=True):
        grids = GRID + ((EXTRA,) if z == 92 else ())
        for row, grid in zip(series, grids, strict=True):
            b, f = row["bound"], row["free"]
            if (
                b["z"],
                f["z"],
                f["order"],
                b["points"],
                b["order"],
                b["lmax"],
                b["upper"],
            ) != (z, z, *grid):
                raise ValueError("wrong state or quadrature")
        coarse, fine = series[:2]
        b, f = fine["bound"], fine["free"]
        vr = combined(fine)
        win = b["windows"]
        parts = win[-1]["partial_eV"]
        scale = (z * ALPHA) ** 3 * HARTREE_EV
        s = dict(
            vr_eV=vr,
            joint_change_eV=vr - combined(coarse),
            frequency_change_eV=sum(parts) - sum(win[-2]["partial_eV"]),
            angular_change_eV=sum(parts[9:]),
            tree_error_eV=max(abs(np.subtract(f["tree_cross_eV"], b["tree_cross_eV"]))),
        )
        if z in OLD:
            irr, single, double, full = OLD[z]
            raw = vr + irr * HARTREE_EV
            test = raw - b["log_moment_eV"]
            s.update(
                single_error_eV=b["single_eV"] - single * HARTREE_EV,
                double_error_eV=f["double_pole_eV"] - double * HARTREE_EV,
                unmatched_eV=raw,
                hypothesis_eV=test,
                point_reference_eV=full * scale,
                hypothesis_error_eV=test - full * scale,
            )
        if z in RR:
            exp, unc, ref, point, shell = RR[z]
            missing = ref - point * scale + vr
            # Subtract the same finite nucleus correction as was added,
            # leaving the matrix element currently missing from our code.
            s.update(
                experimental_eV=exp,
                uncertainty_eV=unc,
                theory_eV=ref,
                literature_size_eV=(shell - point) * scale,
                inferred_irr_eV=exp - missing,
                incomplete_eV=missing,
                incomplete_pull=(missing - exp) / unc,
            )
        if z == 92:
            s.update(extra_change_eV=combined(series[2]) - vr)
            candidate = ref + s["hypothesis_error_eV"]
            s.update(hybrid_eV=candidate, hybrid_pull=(candidate - exp) / unc)
            matrix = np.array(qed.U_TOTAL)
            # Replace the 2005 Table II shell value after applying the
            # independent 1997 finite-size difference to the point test.
            old = qed.se.spherical_shell(z)
            if old.rms_fm != 5.860:
                raise ValueError("different uranium radius")
            delta = s["hypothesis_eV"] + s["literature_size_eV"] - old.matrix_eV[0]
            s["matrix_shift_eV"] = delta
            matrix[0] += delta
            values, _ = qed.se.he_like_levels(matrix)
            s.update(
                lines=qed.stats(
                    {label: values[i] - values[0] for label, i in qed.LINES.items()}
                )
            )
        out[str(z)] = s
    return out


def sources():
    paths = [HERE, *[Path(mod.__file__) for mod in (free, bound, qed, qed.se)]]
    paths.extend(
        HERE.parents[2] / "src/atomx" / p
        for p in (
            "constants.py",
            "angular/clebsch.py",
            "angular/recoupling.py",
            "angular/spinor_harmonics.py",
        )
    )
    return {
        str(p.relative_to(HERE.parents[2])): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths
    }


def high_limits(series):
    for item, grid in zip(series, HIGH, strict=True):
        b, f = item["bound"], item["free"]
        if (
            b["z"],
            f["z"],
            f["order"],
            b["points"],
            b["order"],
            b["lmax"],
            b["upper"],
        ) != (92, 92, *grid):
            raise ValueError("wrong high-frequency input")
    final = series[-1]
    plots = final["bound"]["windows"]
    previous = series[-2]["bound"]["windows"][-1]
    parts = plots[-1]["partial_eV"]
    return dict(
        vr_eV=combined(final),
        joint_change_eV=combined(final) - combined(series[-2]),
        frequency_change_eV=sum(parts) - sum(plots[-2]["partial_eV"]),
        angular_change_eV=sum(parts[33:]),
        quadrature_change_eV=sum(parts[:37]) - sum(previous["partial_eV"]),
    )


def main():
    start = time.perf_counter()
    files = sources()
    jobs = (
        [(92, h) for h in reversed(HIGH)]
        + [(92, EXTRA)]
        + [(z, g) for g in reversed(GRID) for z in CHARGES]
    )
    with ProcessPoolExecutor(max_workers=3) as pool:
        data = dict(zip(jobs, pool.map(run, jobs), strict=True))
    rows = [
        [data[z, g] for g in GRID] + ([data[z, EXTRA]] if z == 92 else [])
        for z in CHARGES
    ]
    high = [data[92, h] for h in HIGH]
    scores = analyze(rows)
    assert files == sources()
    report = dict(
        sources=files,
        rows=rows,
        summary=scores,
        high=high,
        high_summary=high_limits(high),
        affinity=sorted(os.sched_getaffinity(0)),
        compute_and_score_s=time.perf_counter() - start,
        workers_cpu_s=sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2]),
    )
    HERE.with_suffix(".json").write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
