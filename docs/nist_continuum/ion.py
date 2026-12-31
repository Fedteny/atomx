"""High-Z Li-like absolute lines and an independent He-Li difference in U."""

import argparse
import hashlib
import json
import os
import resource
import time
from pathlib import Path

import numpy as np

from atomx.angular.csf_hamiltonian import exact_block_matrix
from atomx.constants import ALPHA, BOHR_RADIUS_FM, HARTREE_EV
from atomx.physics.csf import matrix
from atomx.properties.transitions import kl_screened as se
from docs.nist_continuum import qed
from docs.nist_mixed import mixed

HERE = Path(__file__).resolve().parent
ZS = (83, 90, 92)
# physics/0411247 Table I and II. Order Bi80+, Th87+, U89+ in all lists.
RMS = [5.533, 5.802, 5.860]
LI_F = [[-0.38956, -0.1284], [-0.41585, -0.1306], [-0.42526, -0.1314]]
LI_U = [[0.00003, 0.0001], [0.00002, 0.0001], [0.00002, 0.0001]]
TABLE = {
    "dirac": [2792.164, 4076.681, 4527.884],
    "one_photon": [23.821, -14.459, -28.411],
    "se": [-35.903, -51.120, -56.516],
    "vp": [8.421, 13.561, 15.539],
    "two_photon": [-1.605, -0.956, -0.728],
    "screened_se": [1.579, 2.199, 2.420],
    "screened_vp": [-0.431, -0.680, -0.776],
    "two_loop": [0.21, 0.30, 0.33],
    "recoil": [-0.066, -0.086, -0.095],
    "three_photon": [-0.024, -0.02, -0.02],
    "polarization": [0.005, 0.02, 0.03],
}
DIRAC_U = [0.079, 0.065, 0.076]
TOTAL = [2788.17, 4025.44, 4459.66]
TOTAL_U = [0.21, 0.24, 0.25]
EXPERIMENT = [[2788.14, 0.04], [4025.23, 0.14], [4459.37, 0.21]]
# physics/0501079 VI (interaction, higher, recoil), IV (scr.VP, beyond-Breit).
# Ordered lower 1s2s J=1, upper 1s2p3/2 J=2. Signed, eV.
HE_U = [
    [586.3549, 0.0030, 0.1266, 0.3287, -0.2074],
    [608.3558, 0.0068, 0.0324, 0.0721, 0.0440],
]
ESR = {
    "He-Li": [50.233, 0.046],
    "He": [4509.763, 0.166],
    "external": [50.311, 0.039],
    "MCDF": [49.911, 0.138],
}
ONE = ("se", "vp", "two_loop", "polarization")
LI_ONLY = ("one_photon", "two_photon", "three_photon", "screened_vp", "recoil")
STEP = mixed.STEP


def he_pair(ws, z, waves, sigs):
    matrix._reset_memo_for_ci_build(ws, None)
    args = waves, ws, z, ws["ns"]
    f = matrix._radial_evaluator(*args)
    g = matrix._breit_radial_evaluator(*args)
    return np.array(
        [
            exact_block_matrix(
                block,
                lambda k: 0.0 if k[0] == "h" else f(k),
                breit_evaluator=g,
                verify=False,
            )[0, 0]
            for block in sigs
        ]
    )


def calculate(z, n):
    start = time.perf_counter()
    radius = se.spherical_shell(z).rms_fm
    r = radius / BOHR_RADIUS_FM
    knots = qed.make_knots(n, 11, r / 16, 75.0)
    knots[np.argmin(abs(knots - r))] = r
    ws = qed.prepare_bspline_data(knots, n, 11)
    d = qed.dirac(ws, z, radius)
    s = mixed.channel(ws, z, r, -1)
    p = mixed.channel(ws, z, r, -2)
    states = {
        (1, -1): mixed.ion_orbital(s, 0),
        (2, -1): mixed.ion_orbital(s, 1),
        (2, -2): mixed.ion_orbital(p, 0),
    }
    cache = qed.ConvolCache(ws)
    li = []
    try:
        for k in (-1, -2):
            li.append(mixed.ion_pair(states[1, -1], states[2, k], k, cache, z))
    finally:
        cache.release_shared_banks()
    samples = {
        str(t): [
            sum(v["pair_Ha"]) for entry in li for v in entry["fields"] if v["t"] == t
        ]
        for t in (-STEP, -STEP / 2, STEP / 2, STEP)
    }
    # Independent analytic derivative via closed-core pair traces.
    analytic = np.array([np.sum(a["analytic_F"]) for a in li]) * (z * ALPHA) ** 3
    if z == 92:
        blocks = qed.blocks()
        sigs = [blocks[2], blocks[5]]
        for t, y in samples.items():
            y.extend(
                he_pair(ws, z, {k: x[2][float(t)] for k, x in states.items()}, sigs)
            )
        # Quartic in the linear trajectory. This four-point rule is exact.
        tang = {
            t: he_pair(ws, z, {k: x[0] + t * x[1] for k, x in states.items()}, sigs)
            for t in (-2, -1, 1, 2)
        }
        analytic = np.r_[
            analytic, (tang[-2] - 8 * tang[-1] + 8 * tang[1] - tang[2]) / 12
        ]
    return dict(
        z=z,
        ns=n,
        rms_fm=radius,
        dirac_eV=d[[1, 5]].tolist(),
        samples_Ha=samples,
        analytic_Ha=analytic.tolist(),
        residuals={str(k): x[3] for k, x in states.items()},
        spinor_sha256={
            str(k): hashlib.sha256(x[0].tobytes()).hexdigest()
            for k, x in states.items()
        },
        wall_s=time.perf_counter() - start,
    )


def positions(z, dirac_eV, li, he=None):
    """No total, He or Li line standard is an input to the prediction."""
    i = ZS.index(z)
    common = dirac_eV + sum(TABLE[k][i] for k in ONE)
    other = sum(TABLE[k][i] for k in LI_ONLY)
    out = {"Li": common + other + li}
    if z == 92:
        if he is None:
            raise ValueError("missing U He correction")
        he_other = np.sum(np.subtract(*HE_U[::-1]))
        out["He"] = common + he_other + he
        out["He-Li"] = he_other - other + he - li
        if abs(out["He-Li"] - (out["He"] - out["Li"])) > 1e-9:
            raise ValueError("common terms did not cancel")
    elif he is not None:
        raise ValueError("unexpected He line")
    return out


def score(row):
    z = row["z"]
    i = ZS.index(z)
    tab = se.spherical_shell(z)
    if not row["rms_fm"] == tab.rms_fm == RMS[i]:
        raise ValueError("nuclear identity mismatch")
    x = row["samples_Ha"]

    def slope(t):
        return np.subtract(x[str(t)], x[str(-t)]) / (2 * t)

    half = slope(STEP / 2)
    model = (4 * half - slope(STEP)) / 3
    if model.shape != ((4,) if z == 92 else (2,)):
        raise ValueError("wrong number of branches")
    li_f = se.closed_core_trace(tab.f)[::2]
    bound = se.closed_core_trace(tab.uncertainty)[::2] + LI_U[i]
    diff = li_f - LI_F[i]
    energies = se.closed_core_trace(tab.matrix_eV)[::2]
    if z == 92:
        energies = np.r_[energies, tab.matrix_eV[[2, 6]]]
    d = np.diff(row["dirac_eV"])[0]
    variants = {
        "off": np.zeros_like(model),
        "model": model * HARTREE_EV,
        "bound": energies,
    }
    branches = {}
    for branch, terms in variants.items():
        pos = positions(
            z, d, terms[1] - terms[0], terms[3] - terms[2] if z == 92 else None
        )
        err = {
            k: v - (EXPERIMENT[i][0] if k == "Li" else ESR[k][0])
            for k, v in pos.items()
        }
        branches[branch] = dict(screened_eV=terms.tolist(), lines_eV=pos, error_eV=err)
    return dict(
        branches=branches,
        li_F=li_f.tolist(),
        li_F_residual=diff.tolist(),
        li_F_bound=bound.tolist(),
        trace_ok=bool(np.all(abs(diff) <= bound)),
        table_sum_error_eV=sum(v[i] for v in TABLE.values()) - TOTAL[i],
        table_replaced_error_eV=branches["bound"]["lines_eV"]["Li"] - TOTAL[i],
        screened_error_eV=energies[1] - energies[0] - TABLE["screened_se"][i],
        dirac_error_eV=d - TABLE["dirac"][i],
        analytic_meV=1e3 * HARTREE_EV * max(abs(model - row["analytic_Ha"])),
        half_step_meV=1e3 * HARTREE_EV * max(abs(model - half)),
    )


def report(rows):
    if [(r["z"], r["ns"]) for r in rows] != [(z, n) for z in ZS for n in qed.NS]:
        raise ValueError("incomplete grid")
    scores = [score(r) for r in rows]
    coarse, fine = scores[::2], scores[1::2]
    panel = {}
    grid = 0
    for b in ("off", "model", "bound"):
        vals = [r["branches"][b] for r in fine]
        for old, new in zip(coarse, vals, strict=True):
            for key, y in new["lines_eV"].items():
                grid = max(grid, abs(old["branches"][b]["lines_eV"][key] - y))
        e = [v["error_eV"]["Li"] for v in vals]
        diff = vals[-1]["error_eV"]["He-Li"]
        panel[b] = dict(
            li_mae_eV=np.mean(np.abs(e)),
            li_error_eV=e,
            li_within_1u=int(
                sum(abs(t) <= u for t, (_, u) in zip(e, EXPERIMENT, strict=True))
            ),
            differential_eV=vals[-1]["lines_eV"]["He-Li"],
            error_eV=diff,
            pull=diff / ESR["He-Li"][1],
            alternate_pull=diff / np.hypot(0.037, 0.037),
            he_absolute_error_eV=vals[-1]["error_eV"]["He"],
        )
    delta = abs(panel["bound"]["error_eV"])
    # Sensitivity only, without changing the old three-photon entry.
    # In He-Li the 2s,2p3/2 terms recur. Combine their coefficients
    # before propagating the tabulated uncertainty on each F.
    f = se.spherical_shell(92)
    coeff = np.array([0.0, 0.5, 0.5, 0.0, 0.0, -0.75, -0.25, 0.0])
    scr = coeff @ f.matrix_eV
    if (
        abs(scr + panel["off"]["differential_eV"] - panel["bound"]["differential_eV"])
        > 1e-10
    ):
        raise ValueError("shared screened operator did not close")
    ses_bound_eV = abs(coeff) @ f.uncertainty * (92 * ALPHA) ** 3 * HARTREE_EV
    sensitivity = dict(
        screened_eV=scr,
        screened_F_table_bound_eV=ses_bound_eV,
        li_three_photon_u_eV=0.02,
        one_u_margin_eV=ESR["He-Li"][1] - delta,
        robust_to_three_photon=bool(delta + 0.02 <= ESR["He-Li"][1]),
    )
    targets = dict(
        trace=all(r["trace_ok"] for r in scores),
        closure=all(
            max(
                abs(r[k])
                for k in (
                    "table_sum_error_eV",
                    "table_replaced_error_eV",
                    "screened_error_eV",
                )
            )
            < 0.015
            for r in scores
        ),
        dirac=all(
            abs(r["dirac_error_eV"]) <= u for r, u in zip(fine, DIRAC_U, strict=True)
        ),
        numerical=grid < 0.0005
        and all(max(r["analytic_meV"], r["half_step_meV"]) < 0.5 for r in scores),
        li=panel["bound"]["li_within_1u"] == 3,
        differential=delta <= ESR["He-Li"][1]
        and delta < min(abs(panel[k]["error_eV"]) for k in ("off", "model")),
    )
    return dict(
        sensitivity=sensitivity,
        gates={k: bool(v) for k, v in targets.items()},
        summary=panel,
        grid_meV=grid * 1e3,
        details=scores,
        external_error_eV={
            k: ESR[k][0] - ESR["He-Li"][0] for k in ("external", "MCDF")
        },
    )


def sources():
    files = [
        Path(__file__).resolve(),
        Path(qed.__file__).resolve(),
        Path(mixed.__file__).resolve(),
        Path(se.__file__).resolve(),
        qed.HERE / "qed.json",
    ]
    return {str(p.relative_to(qed.ROOT)): qed.sha(p) for p in files}


def run():
    start, cpu = time.perf_counter(), time.process_time()
    identity = sources()
    rows = [calculate(z, n) for z in ZS for n in qed.NS]
    result = report(rows)
    if sources() != identity:
        raise ValueError("changed sources")
    return dict(
        base="b9bad44f",
        source_sha256=identity,
        raw=rows,
        report=result,
        inputs=dict(
            Z=ZS,
            rms_fm=RMS,
            li_ebit_eV_u=EXPERIMENT,
            esr_eV_u=ESR,
            li_terms_eV=TABLE,
            li_total_eV=TOTAL,
            li_total_u=TOTAL_U,
            dirac_u=DIRAC_U,
            he_u_terms_eV=HE_U,
            li_primary_table=mixed.ION_SOURCE,
            he_primary_table=se.SOURCE,
            pdf_sha256={k: qed.PDFS[k] for k in ("0411247", "physics-0501079")},
            esr_doi="10.1038/s41586-023-06910-y",
            li_F=LI_F,
            li_F_u=LI_U,
        ),
        cost=dict(
            wall_s=time.perf_counter() - start,
            cpu_s=time.process_time() - cpu,
            rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            load=os.getloadavg(),
            affinity=sorted(os.sched_getaffinity(0)),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    out = parser.parse_args().output
    data = run()
    if out:
        out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(data["report"]["gates"], data["cost"])
