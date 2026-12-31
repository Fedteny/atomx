"""Independent short-distance, correlation, VP diagram and U90+ data checks."""

import argparse
import hashlib
import json
import os
import resource
import time
from pathlib import Path

import numpy as np

from atomx.constants import ALPHA, HARTREE_EV
from atomx.properties.transitions import kl_screened as se
from atomx.properties.transitions import screening_response as sr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
Z_GRID = {20: 3.478, 40: 4.270, 54: 4.787, 83: 5.533, 92: 5.860}
RESOLUTIONS = ((120, 128), (160, 160))
CELLS = (80, 110)
LS_ORDER = ("1S", "2s_singlet", "2s_triplet", "3P0", "3P1", "1P1", "3P2", "offdiag")
LINES = {"w": 5, "x": 6, "y": 4, "z": 2}


def ls_to_jj(coeff):
    """Apply the fixed relative phase of Eq. (4), physics/0501079."""
    v = np.array(coeff, dtype=float, copy=True)
    if v.shape != (8,) or not np.isfinite(v).all():
        raise ValueError("expected eight real LS matrix elements")
    block = np.array([[v[4], v[7]], [v[7], v[5]]])
    r = np.array([[np.sqrt(2), -1], [1, np.sqrt(2)]]) / np.sqrt(3)
    h = r.T @ block @ r
    v[4], v[5], v[7] = h[0, 0], h[1, 1], h[0, 1]
    return v


def contact(radial):
    pair = radial.pair
    states = [
        pair("1s", "1s", 0),
        pair("1s", "2s", 1),
        pair("1s", "2s", -1),
        pair("1s", "2p", -1),
        pair("1s", "2p", -1),
        pair("1s", "2p", 1),
        pair("1s", "2p", -1),
        sr.Contact(0, 0),
    ]
    ls = np.array([t.coefficients for t in states])
    jj = np.column_stack([ls_to_jj(a) for a in ls.T])
    holes = {}
    for branch, include in (("one_s_only", False), ("all", True)):
        holes[branch] = {
            h: radial.neon_hole(h, include).coefficients.tolist()
            for h in ("K", "L1", "L2", "L3")
        }
    independent = np.column_stack([se.one_s_pair_subset(c) for c in jj.T])
    old = np.array([holes["one_s_only"][k] for k in ("K", "L2", "L3")])
    return dict(
        contact=[[t.nuclear, t.pair] for t in states],
        ls=ls.tolist(),
        jj=jj.tolist(),
        holes=holes,
        one_s_trace_error=np.max(abs(independent - old)),
        spectral_error=radial.spectral_error,
        orthogonality=radial.overlap,
        residual=radial.residual,
    )


def compute():
    start = time.perf_counter()
    nr = []
    for n in CELLS:
        before = time.perf_counter()
        basis = sr.CoulombContact(n)
        terms = contact(basis)
        terms["bethe"] = sr.bethe_response_1s2(basis)
        terms["velocity"] = sr.bethe_response_1s2(basis, gauge="velocity")
        stop = time.perf_counter()
        history = sr.double_excitations(basis, 16)
        nr.append(
            dict(
                cells=n,
                terms=terms,
                doubles_Ha=history,
                contact_s=stop - before,
                doubles_s=time.perf_counter() - stop,
            )
        )
    fine = sr.CoulombContact(220)
    extended = sr.bethe_response_1s2(fine)
    velocity = sr.bethe_response_1s2(fine, gauge="velocity")
    pilot = [
        sr.screened_uehling_1s2(92, Z_GRID[92], n, t) for n, t in ((120, 64), (160, 96))
    ]
    tick = time.perf_counter()
    vp = [
        sr.screened_uehling_1s2(z, r, n, t)
        for z, r in Z_GRID.items()
        for n, t in RESOLUTIONS
    ]
    return dict(
        nr=nr,
        vp=vp,
        pilot=pilot,
        bethe_220=extended,
        velocity_220=velocity,
        stage_s=dict(nr_and_pilot=tick - start, vp=time.perf_counter() - tick),
    )


# Controls. None of the numerical kernels accepts a reference correction.
PAPERS = {
    "https://arxiv.org/pdf/1001.0406": "f7ed4ddcb1936abcdafeb4894b3b2441b0e78b7ba7a8601a4a9e5156fcb0774e",
    "https://arxiv.org/pdf/quant-ph/9707015": "aa30df51f372add04eef53ff0af2531cf524d8f1a80acc3c8ae5de4cd800f50d",
    "https://arxiv.org/pdf/2206.14161": "9c1e191f81e085431f65040f8aac3fd10bd82fb9a2c53f9dcc4b94233ae2f4e6",
    se.SOURCE: se.PDF_SHA256,
}
EXPECTED = [
    [-0.65955048, 1 / 16, 0.425033],
    [-0.13774461, 1 / 81, 0.089554],
    [-0.08975644, 0, 0.067317],
    [-0.03647876, 0, 0.027359],
    [-0.03647876, 0, 0.027359],
    [0.00315846, 1 / 243, -0.006954],
    [-0.03647876, 0, 0.027359],
    [0.0, 0.0, 0.0],
]
# arXiv:quant-ph/9707015, Table 2. Graphs a,b and allowed last-place errors.
VP_REFERENCES = {
    20: (0.0090, 0.0010, 0.0001, 0.0001),
    40: (0.0807, 0.0091, 0.0001, 0.0001),
    54: (0.234, 0.027, 0.001, 0.001),
    83: (1.455, 0.156, 0.001, 0.001),
    92: (2.493, 0.256, 0.002, 0.001),
}
# physics/0501079 Tables IV, VI. Signed energies in eV including nuclear
# polarization. The embedded screened VP is the same 1997 calculation.
U_TOTAL = [
    -129569.84,
    -33288.42,
    -33543.06,
    -33291.13,
    -33400.62,
    -28959.44,
    -29033.12,
    12.383,
]
U_TWO = [-8.002, -3.8259, -1.2301, -4.4740, -1.6798, -0.6677, -0.4725, 0.1031]
# PRL 134, 153001, Table I. Line, experimental value, statistical uncertainty,
# reported external theory. Common calibration error modeled separately.
MEASURED = {
    "w": [100613.0, 13.0, 100610.68],
    "x": [100545.1, 7.0, 100536.95],
    "y": [96161.1, 6.6, 96169.43],
    "z": [96028.4, 4.9, 96027.07],
}
CAL = 2.5


def stats(energy):
    if energy.keys() != MEASURED.keys() or not np.isfinite(list(energy.values())).all():
        raise ValueError("need the entire four-line panel")
    delta = np.array([energy[k] - MEASURED[k][0] for k in LINES])
    u = np.array([MEASURED[k][1] for k in LINES])
    covariance = np.diag(u**2) + CAL**2
    pull = delta / np.sqrt(covariance.diagonal())
    return dict(
        lines_eV=energy,
        err_eV=dict(zip(LINES, delta, strict=True)),
        mae_eV=np.mean(abs(delta)),
        within_1u=int(sum(abs(pull) <= 1)),
        pulls=dict(zip(LINES, pull, strict=True)),
        quadratic=delta @ np.linalg.solve(covariance, delta),
        err_w_minus_y_eV=delta[0] - delta[2],
        err_x_minus_z_eV=delta[1] - delta[3],
    )


def uranium(vp, terms):
    """Preserve Table VI unspecified nuclear polarization by subtraction."""
    if vp["z"] != 92 or abs(vp["rms_fm"] - 5.86) > 1e-6:
        raise ValueError("inconsistent nuclear field")
    a, b = VP_REFERENCES[92][:2]
    if abs(a + b - 0.122 + 0.003 - 2.630) > 1e-12:
        raise ValueError("inconsistent graph ledger")
    bare = np.array(U_TOTAL)
    bare[0] -= a + b
    restored = bare.copy()
    restored[0] += sum(vp["graph_a_eV"]) + sum(vp["graph_b_eV"])
    # Replace the *entire* two-electron QED term in a separate stress test.
    za = 92 * ALPHA
    log = -2 * np.log(za)
    logs = (
        np.array(terms["jj"])
        @ np.array([log, ALPHA * log, za**2 * log**2])
        * (za**3 * HARTREE_EV)
    )
    branches = {
        "old": U_TOTAL,
        "off": bare,
        "vp": restored,
        "logs_only": np.subtract(U_TOTAL, U_TWO) + logs,
    }
    panel = {}
    for k, v in branches.items():
        e, w = se.he_like_levels(v)
        panel[k] = stats({label: e[i] - e[0] for label, i in LINES.items()})
        panel[k].update(
            packed_eV=list(v), levels_eV=e.tolist(), p_half_weights=w.tolist()
        )
    panel["external"] = stats({k: x[2] for k, x in MEASURED.items()})
    return dict(panel=panel, log_terms_eV=logs.tolist())


def vp_checks(rows):
    if [(x["z"], x["ns"], x["n_quad"]) for x in rows] != [
        (z, n, t) for z in Z_GRID for n, t in RESOLUTIONS
    ]:
        raise ValueError("missing nuclear charge or resolution")

    def graphs(row):
        return np.array([sum(row["graph_a_eV"]), sum(row["graph_b_eV"])])

    report = {}
    for lo, hi in zip(rows[::2], rows[1::2], strict=True):
        z = hi["z"]
        ref = np.array(VP_REFERENCES[z])
        values = graphs(hi)
        diff = values - ref[:2]
        report[str(z)] = dict(
            ab_eV=values.tolist(),
            err_meV=(1e3 * diff).tolist(),
            delta_grid_meV=1e3 * np.max(abs(values - graphs(lo))),
            delta_field_meV=1e3
            * max(
                np.max(abs(np.subtract(v["graph_a_eV"], v["finite_a_eV"])))
                for v in (lo, hi)
            ),
            bare_error_Ha=max(
                np.max(abs(np.subtract(v["bare_Ha"], v["reference_Ha"])))
                for v in (lo, hi)
            ),
            rms_error_fm=max(abs(v["rms_fm"] - Z_GRID[z]) for v in (lo, hi)),
            pass_table=bool(np.all(abs(diff) <= ref[2:])),
        )
    return report


def doubles(rows):
    out = []
    for row in rows:
        d = row["doubles_Ha"]
        terms = {
            h: {k: np.cumsum(v) for k, v in block.items()}
            for h, block in d["holes"].items()
        }
        total = {h: sum(p.values()) for h, p in terms.items()}
        if not all(
            v.shape == (17,) and max(np.diff(v)) <= 1e-12 for v in total.values()
        ):
            raise ValueError("invalid doubles series")
        shifts = (total["K"] - total["L23"]) * HARTREE_EV
        last = {
            k: (v[-1] - terms["L23"][k][-1]) * HARTREE_EV for k, v in terms["K"].items()
        }
        out.append(
            dict(
                cells=row["cells"],
                he_Ha=np.cumsum(d["helium"]).tolist(),
                m_error_Ha=np.max(abs(total["L23"] - total["L23_m1"])),
                hole_Ha={h: v[-1] for h, v in total.items()},
                increments_KL_eV=last,
                KL_eV=shifts.tolist(),
            )
        )
    change = []
    for last in (10, 16):
        change.append(
            dict(
                lmax=last,
                radial_meV=1e3 * abs(out[1]["KL_eV"][last] - out[0]["KL_eV"][last]),
                angular_meV=1e3
                * max(abs(s["KL_eV"][last] - s["KL_eV"][last - 2]) for s in out),
            )
        )
    return dict(grids=out, checks=change)


def score(raw):
    nr = raw["nr"]
    if [row["cells"] for row in nr] != list(CELLS):
        raise ValueError("missing contact grid")
    a, b = [x["terms"] for x in nr]
    err = np.max(abs(np.subtract(b["ls"], EXPECTED)), axis=0)
    change = np.max(abs(np.subtract(b["ls"], a["ls"])))
    trace = max(row["terms"]["one_s_trace_error"] for row in nr)
    delta = {k: np.subtract(x["K"], x["L3"]).tolist() for k, x in b["holes"].items()}
    diag = doubles(nr)
    vp = vp_checks(raw["vp"])
    u = uranium(raw["vp"][-1], b)
    s = u["panel"]

    def converged(x):
        return max(x["radial_meV"], x["angular_meV"]) < 2

    bethe = b["bethe"]
    energy = (
        (92 * ALPHA) ** 3
        * HARTREE_EV
        * (-2 * np.log(92 * ALPHA) * b["ls"][0][0] + bethe["a50"])
    )
    # Independent internal consistency of the three published fits to the
    # 1/Z coefficients in arXiv:1001.0406, Tables III-V. Diagnostic only.
    p = 1 / (8 * np.pi)
    d_ref = (3 * EXPECTED[0][0] + 7 * p) / 4
    closure = (
        164 / 15 * p
        - 14 / 3 * p * (4 / 3 - np.log(2))
        + 4 / 3 * ((19 / 30 - 2.98412856) * d_ref + 2 / np.pi * 0.01229928)
    )
    ga = raw["bethe_220"]
    gv = raw["velocity_220"]
    cross = max(
        abs(ga["derivative"] - gv["derivative"]),
        abs(ga["derivative"] - b["bethe"]["derivative"]),
        abs(gv["derivative"] - b["velocity"]["derivative"]),
    )
    response = dict(
        gauge_and_grid_error=cross,
        literature_closure=closure,
        literature_closure_error=closure - 1.658816,
        leading_NR_U_eV=energy,
        full_ref_U_eV=U_TWO[0],
        a50_error=bethe["a50"] - 1.658816,
        derivative_error=bethe["derivative"] + 0.01229928,
        grid_a50_error=bethe["a50"] - raw["bethe_220"]["a50"],
    )
    checks = dict(
        literature_closure=abs(response["literature_closure_error"]) < 2e-6,
        gauges=cross < 1e-7,
        beta=max(
            abs(bethe["trk"] - 1),
            abs(bethe["moment"] - 2),
            abs(bethe["beta"] - 2.98412856),
        )
        < 1e-8
        and max(
            abs(bethe["derivative"] - bethe["finite_field"]),
            abs(bethe["derivative_sum_rule_error"]),
        )
        < 1e-6,
        a50=abs(response["a50_error"]) < 2e-6,
        contact=max(change, max(err)) < 2e-6
        and trace < 1e-11
        and all(
            max(
                t["orthogonality"],
                t["residual"],
                t["spectral_error"],
                np.max(
                    abs(np.subtract(t["holes"]["all"]["L2"], t["holes"]["all"]["L3"]))
                ),
            )
            < 1e-11
            for t in (a, b)
        ),
        helium=all(
            abs(x["he_Ha"][10] + 0.046663) < 0.0002 and x["m_error_Ha"] < 1e-10
            for x in diag["grids"]
        ),
        initial_doubles=converged(diag["checks"][0]),
        extended_doubles=converged(diag["checks"][1]),
        vp=all(
            v["pass_table"]
            and max(v["delta_grid_meV"], v["delta_field_meV"]) < 0.1
            and v["bare_error_Ha"] < 1e-7
            and v["rms_error_fm"] < 1e-6
            for v in vp.values()
        ),
        experiment=s["vp"]["within_1u"] == 4
        and s["vp"]["mae_eV"] < s["external"]["mae_eV"],
    )
    return dict(
        bethe=response,
        gates={k: bool(v) for k, v in checks.items()},
        coefficient_error=err.tolist(),
        grid_coefficient_error=change,
        KL_coefficients=delta,
        doubles=diag,
        vp=vp,
        uranium=u,
    )


def sources():
    base = ROOT / "src/atomx"
    paths = [
        Path(__file__).resolve(),
        Path(sr.__file__).resolve(),
        Path(se.__file__).resolve(),
    ]
    paths.extend(
        base / k
        for k in (
            "constants.py",
            "angular/wigner.py",
            "potentials/nuclear.py",
            "numerics/bspline/basis.py",
            "numerics/bspline/knots.py",
            "numerics/bspline/dirac_assembly.py",
            "numerics/bspline/convol.py",
            "corrections/qed.py",
            "corrections/dbsr_breit.py",
            "properties/transitions/kl_magnetic.py",
        )
    )
    return {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths
    }


def run():
    source = sources()
    start, cpu, load = time.perf_counter(), time.process_time(), os.getloadavg()
    raw = compute()
    result = score(raw)
    if source != sources():
        raise RuntimeError("source drift")
    return dict(
        base="43571bc0",
        source_sha256=source,
        pdf_sha256=PAPERS,
        comparison=dict(
            LS_order=LS_ORDER,
            JJ_order=se.ORDER,
            coefficients=EXPECTED,
            graph_references=VP_REFERENCES,
            total_eV=U_TOTAL,
            two_eV=U_TWO,
            lines=MEASURED,
            common_calibration_eV=CAL,
            experiment="https://doi.org/10.1103/PhysRevLett.134.153001",
        ),
        raw=raw,
        report=result,
        run=dict(
            wall_s=time.perf_counter() - start,
            cpu_s=time.process_time() - cpu,
            affinity=sorted(os.sched_getaffinity(0)),
            load_start=load,
            load_end=os.getloadavg(),
            peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    out = p.parse_args().output
    record = run()
    if out:
        out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(record["report"]["gates"], record["run"])
