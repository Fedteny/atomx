"""He-like K emission. See qed.md for frozen source, operators and scoring."""

import argparse
import hashlib
import json
import os
import re
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import expit

from atomx.angular.clebsch import clebsch_gordan
from atomx.angular.csf_hamiltonian import csf_signature, exact_block_matrix
from atomx.config.csf import enumerate_jj_csfs
from atomx.constants import ALPHA, BOHR_RADIUS_FM, C_SQ, HARTREE_EV
from atomx.corrections.qedmod.shabaev import _eval_coeff_pair
from atomx.numerics.bspline.basis import prepare_bspline_data
from atomx.numerics.bspline.convol import ConvolCache, compute_slater_gk_cell
from atomx.numerics.bspline.dirac_assembly import build_dirac_matrices, solve_dirac
from atomx.numerics.bspline.knots import make_knots
from atomx.physics.csf import matrix
from atomx.potentials.nuclear import _getcpr
from atomx.properties.transitions import kl_screened as se
from docs.nist_mixed import mixed

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SHELLS = ((1, -1), (2, -1), (2, 1), (2, -2))
NS = (120, 160)
GRID = {16: 3.263, 18: 3.427}
STEP = mixed.STEP


def fermi(z, rms):
    """Two-parameter Fermi potential for the source rms (fm)."""
    a = 2.30 / (4 * np.log(3.0))
    c = _getcpr(rms, a)
    r = np.linspace(0, c + 45 * a, 4097)
    u, w = np.polynomial.legendre.leggauss(6)
    half = 0.5 * r[1]
    x = r[:-1, None] + half * (1 + u)
    y = x * expit((c - x) / a)

    def integ(v):
        return np.r_[0.0, np.cumsum((v @ w) * half)]

    outer, inner = integ(y), integ(x * y)
    if abs(np.sqrt(integ(x**3 * y)[-1] / inner[-1]) - rms) > 1e-7:
        raise ArithmeticError("Fermi rms mismatch")
    u = inner[1:] / r[1:] + outer[-1] - outer[1:]
    v = -z * BOHR_RADIUS_FM * np.r_[outer[-1], u] / inner[-1]
    grid = r / BOHR_RADIUS_FM
    spline = CubicSpline(grid, v)
    return lambda x: -z / x if x > grid[-1] else float(spline(x))


def dirac(ws, z, rms):
    """Fermi Dirac energy of the valence orbital relative to H-like 1s."""
    n = ws["ns"]
    v = fermi(z, rms) if rms else lambda x: -z / x
    e = {}
    for k in (-1, 1, -2):
        h, s = build_dirac_matrices(n, k, z, ws, v)
        d = solve_dirac(h, s, n, k, refine_rydberg=False)
        roots = d.eigenvalues[d.eigenvalues > -C_SQ]
        e[k] = roots[int(k > 0) :] * HARTREE_EV
    a, b = e[-1][:2]
    p, q = e[1][0], e[-2][0]
    return np.array([a, b, b, p, p, q, q, 0.0])


def blocks():
    keys = {}
    for config in ("1s2", "1s1 2s1", "1s1 2p1"):
        for c in enumerate_jj_csfs(config):
            s = c.subshells[-1]
            key = (s.n, s.kappa, c.total_J2 // 2)
            if key in keys:
                raise ValueError("ambiguous two-electron CSF")
            keys[key] = csf_signature(c)
    if len(keys) != 7:
        raise ValueError("incomplete two-electron basis")
    return [
        [keys[1, -1, 0]],
        [keys[2, -1, 0]],
        [keys[2, -1, 1]],
        [keys[2, 1, 0]],
        [keys[2, 1, 1], keys[2, -2, 1]],
        [keys[2, -2, 2]],
    ]


def interaction(ws, z, waves, csfs):
    """Static pair only. No Dirac one-body or radiative contribution."""
    matrix._reset_memo_for_ci_build(ws, None)
    args = waves, ws, z, ws["ns"]
    radial = matrix._radial_evaluator(*args)
    breit = matrix._breit_radial_evaluator(*args)

    def pair(key):
        return 0.0 if key[0] == "h" else radial(key)

    mats = [
        exact_block_matrix(sig, pair, breit_evaluator=breit, verify=False)
        for sig in csfs
    ]
    return np.r_[np.concatenate([m.diagonal() for m in mats]), -mats[4][0, 1]]


def calculate(z, ns):
    start = time.perf_counter()
    rms = GRID[z]
    r = rms / BOHR_RADIUS_FM
    knots = make_knots(ns, 11, r / 16, 75.0)
    knots[np.argmin(abs(knots - r))] = r
    ws = prepare_bspline_data(knots, ns, 11)
    original = dirac(ws, z, rms)
    point = dirac(ws, z, None)
    exact = []
    for n, k in SHELLS:
        gamma = np.sqrt(k * k - (z * ALPHA) ** 2)
        exact.append(
            C_SQ
            * HARTREE_EV
            * (1 / np.sqrt(1 + (z * ALPHA / (n - abs(k) + gamma)) ** 2) - 1)
        )
    err = 1e3 * max(abs(point[[0, 1, 3, 5]] - exact))
    states = {}
    tangent = {}
    angular = {}
    spinors = {}
    csfs = blocks()
    for k in (-1, 1, -2):
        e, c, a, g = mixed.channel(ws, z, r, k)
        # Equal-order positive-kappa solvers carry an extra 1p root.
        i = int(k > 0)
        branch = e[i:], c[:, i:], a[i:, i:], g
        for n, kap in SHELLS:
            if kap != k:
                continue
            state = mixed.ion_orbital(branch, n - 1 if k == -1 else 0)
            x, dx, pt, log = state
            if (
                abs(
                    log["energy_Ha"] * HARTREE_EV
                    - original[{(1, -1): 0, (2, -1): 1, (2, 1): 3, (2, -2): 5}[n, k]]
                )
                > 0.01
            ):
                raise ValueError("lost valence state")
            s = np.sign(_eval_coeff_pair(*x, ws, 0.2 / z)[0])
            if s == 0:
                raise ArithmeticError("radial phase")
            states[n, k] = state
            tangent[n, k] = dx * s
            spinors[n, k] = {t: f * s for t, f in {0: x, **pt}.items()}
    values = {
        t: interaction(ws, z, {key: x[t] for key, x in spinors.items()}, csfs)
        for t in (0, -STEP, -STEP / 2, STEP / 2, STEP)
    }
    # Each pair integral on x+t*dx is quartic. A four-point derivative
    # is exact on this path. dx came from the independent spectral sum.
    tvals = {
        t: interaction(
            ws, z, {key: x[0] + t * tangent[key] for key, x in spinors.items()}, csfs
        )
        for t in (-2, -1, 1, 2)
    }
    d = (tvals[-2] - 8 * tvals[-1] + 8 * tvals[1] - tvals[2]) / 12
    cache = ConvolCache(ws)
    try:
        phase = ls_check(ws, z, spinors, csfs, cache)
        for k in (-1, -2):
            parts = mixed.ion_pair(states[1, -1], states[2, k], k, cache, z)
            angular[str(k)] = np.sum(parts["analytic_F"])
    finally:
        cache.release_shared_banks()
    spinor_hash = {
        str(key): hashlib.sha256(x[0].tobytes()).hexdigest()
        for key, x in spinors.items()
    }
    return dict(
        z=z,
        ns=ns,
        point_error_meV=err,
        point_eV=point.tolist(),
        spinor_sha256=spinor_hash,
        tangent_Ha=d.tolist(),
        ls_error_Ha=phase,
        rms_fm=rms,
        dirac_eV=original.tolist(),
        pair_Ha={str(float(t)): v.tolist() for t, v in values.items()},
        angular_F=angular,
        stationary={str(k): v[-1] for k, v in states.items()},
        wall_s=time.perf_counter() - start,
    )


def ls_check(ws, z, spinors, csfs, cache):
    """NR signed analytic control with identical p radials and Q=0."""
    sampled = {k: (a[0][0], np.zeros(ws["ns"])) for k, a in spinors.items()}
    sampled[2, 1] = sampled[2, -2]
    g = compute_slater_gk_cell(*sampled[1, -1], *sampled[2, -2], ws, 1, cache)
    m = interaction(ws, z, sampled, csfs)
    r = np.array([[np.sqrt(2.0), -1], [1, np.sqrt(2.0)]]) / np.sqrt(3.0)
    a = r @ np.array([[m[4], m[7]], [m[7], m[5]]]) @ r.T
    err = max(abs(a[0, 1]), abs(a[1, 1] - a[0, 0] - 2 * g / 3))
    if not (g > 0 and err < 1e-10):
        raise ArithmeticError("incorrect LS rotation or signed exchange")
    return float(err)


INPUT_DIGEST = "defceeff580d3be74d9ff20b42bdbbaf5c0459076e8573819cf8ef6e9fedd350"
PDFS = {
    "physics-0501079": se.PDF_SHA256,
    "0411247": "c9d0601f8fc53457d89417b7f33a29230e669e3f0fa4efacb83326f2ebe78d94",
    "1802.05970": "f1cb6aefce0aa68be4e3149fd18d2e085d9d85d1d62ef689cd0b487b5fb4f207",
    "2212.02310": "01bf2797f87cdae0002bedefbbf262593da7ecbc08b76e40a1755fc8501756e9",
    "1810.08968": "4ed68c59bf00f1b5af0980e743d4f84ca7db0f87f77c849c571285c901dbc4e8",
    "2206.14161": "9c1e191f81e085431f65040f8aac3fd10bd82fb9a2c53f9dcc4b94233ae2f4e6",
}
EXPERIMENTS = {
    "S_z": (
        16,
        "z",
        2430.3685,
        0.0097,
        "https://arxiv.org/pdf/2212.02310",
        "Table II, XOP",
    ),
    "Ar_z": (
        18,
        "z",
        3104.1605,
        0.0077,
        "https://doi.org/10.1103/PhysRevLett.109.043005",
        "Abstract, also 1810.08968 Table IV",
    ),
    "Ar_w": (
        18,
        "w",
        3139.5927,
        0.0080,
        "https://arxiv.org/pdf/1802.05970",
        "Table VI, total",
    ),
}
EXTERNAL = {"S_z": 3223.781337 - 793.4292528, "Ar_z": 3104.1504, "Ar_w": 3139.5842}
LINES = {"w": 5, "x": 6, "y": 4, "z": 2}
COLUMNS_VI = (
    "dirac",
    "interaction",
    "qed_1",
    "qed_2_check",
    "qed_high",
    "recoil",
    "total_check",
)
COLUMNS_IV = ("se_check", "vp", "two_photon", "qed_2_iv_check")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_text(folder, key):
    file = folder / (key + ".pdf")
    if sha(file) != PDFS[key]:
        raise ValueError("unexpected PDF version: " + key)
    return subprocess.check_output(
        ["pdftotext", "-layout", str(file), "-"], text=True
    ).replace("−", "-")


def table_block(doc, z, ncols):
    # pdftotext interleaves two-column Table IV with Tables II and III.
    # Anchor each line on the left-column state; never match Z in the right.
    chunk = re.split(rf"^\s*{z}\s+\(1s\)2\s+", doc, maxsplit=1, flags=re.M)[1]
    rows = []
    for i, key in enumerate(
        (
            "",
            "(1s2s)0",
            "(1s2s)1",
            "(1s2p1/2 )0",
            "(1s2p1/2 )1",
            "(1s2p3/2 )1",
            "(1s2p3/2 )2",
            "off-diag.",
        )
    ):
        if i:
            # Table III labels appear at the left margin. Require the matching
            # state in both left and right columns of the Table IV continuation.
            state = re.escape(key)
            suffix = (r"(?=.*" + state + r")") if ncols == 4 else ""
            chunk = re.split(
                r"^ *" + state + r" +" + suffix, chunk, maxsplit=1, flags=re.M
            )[1]
        fields = chunk.splitlines()[0].split()[:ncols]
        rows.append([float(s.split("(")[0]) for s in fields])
    return np.array(rows).T


def read_inputs(folder):
    files = {key: checked_text(folder, key) for key in PDFS}
    doc = files["physics-0501079"]
    v7 = doc.partition("TABLE VII:")[2]
    for z in se.CHARGES:
        radius, source = se._ROWS[z]
        row = re.search(rf"^\s*{z}\s+(-.*)$", doc.partition("TABLE II:")[2], re.M)[1]
        radius_line = re.search(rf"^\s*{z}\s+(\d\.\d+).*", v7, re.M)[1]
        if " ".join(row.split()) != source or float(radius_line) != radius:
            raise ValueError(f"Table II or VII source mismatch at Z={z}")
    for key, tokens in {
        "2212.02310": ["Exp.(thiswork)2430.3685(97)"],
        "1802.05970": ["3139.5927(50)(63)(80)ThisWork"],
        "1810.08968": [
            "3104.1605(77)",
            "3139.5842(10)3126.2917(9)3123.5365(9)3104.1504(9)",
        ],
        "2206.14161": [
            "3223.781337(80)",
            "793.4292528(89)",
            "4120.66636(13)",
            "1016.517087(15)",
        ],
        "0411247": [
            f"{z}{r:.3f}{s:.4f}(2){p:.4f}(2)" for z, (r, s, p, _) in mixed.ION.items()
        ],
    }.items():
        if not all(t in "".join(files[key].split()) for t in tokens):
            raise ValueError(f"missing control in {key}")
    out = {}
    for z in GRID:
        vi = table_block(doc.partition("TABLE VI:")[2], z, 7)
        iv = table_block(doc.partition("TABLE IV:")[2], z, 4)
        line = re.search(rf"^\s*{z}\s+(\d\.\d+.*)$", v7, re.M)[1]
        rms, *energies = [float(s.split("(")[0]) for s in line.split()]
        if rms != GRID[z] or len(energies) != 7:
            raise ValueError("unexpected Table VII row")
        point = files["2206.14161"].partition("TABLE I.")[2]
        row = re.search(rf"^\s*{z}\s+(-.*)$", point, re.M)[1]
        f = [float(m.replace(" ", "")) for m in re.findall(r"-?\d\.\d+ +\d+", row)]
        if len(f) != 8:
            raise ValueError("unexpected point nucleus row")
        out[str(z)] = dict(
            zip(COLUMNS_VI + COLUMNS_IV, np.vstack((vi, iv)).tolist(), strict=True),
            z=z,
            rms_fm=rms,
            ionization_check=energies,
            point_2022_F=f,
        )
    source = files["1810.08968"].partition("TABLE I.")[2].partition("TABLE II.")[0]
    rows = {}
    for potential in ("Coulomb", "LDF", "CH"):
        fields = re.findall(rf"^.*?\b{potential} +(-?\d[.\d -]+)$", source, re.M)
        values = np.array([[float(x) for x in line.split()] for line in fields])
        if values.shape != (8, 8):
            raise ValueError("invalid 2018 matrix")
        rows[potential] = values.tolist()
    out["18"]["table_2018"] = rows
    return out


def m_scheme(f, subshell, hole_m):
    """Independent diagonal Slater expectation after removing one m state."""
    angular = {"K": 1, "L1": 1, "L2": 1, "L3": 3}
    if subshell not in angular or abs(hole_m) > angular[subshell] or hole_m % 2 != 1:
        raise ValueError("invalid one-hole state")
    occupied = {
        k: [m for m in range(-j, j + 1, 2) if (k, m) != (subshell, hole_m)]
        for k, j in angular.items()
    }
    e = f[0] if len(occupied["K"]) == 2 else 0.0
    for shell, first, lowest in (("L1", 1, 0), ("L2", 3, 0), ("L3", 5, 1)):
        j = angular[shell]
        for a in occupied["K"]:
            for b in occupied[shell]:
                for J in (lowest, lowest + 1):
                    cg = clebsch_gordan(1, a, j, b, 2 * J, a + b)
                    e += cg * cg * f[first + J - lowest]
    return float(e)


def pair_audit():
    out = {}
    for z in se.CHARGES:
        tab = se.spherical_shell(z)
        v = se.one_s_pair_subset(tab.f)
        check = max(
            abs(e - m_scheme(tab.f, s, m))
            for e, s, j in zip(v, ("K", "L2", "L3"), (1, 1, 3), strict=True)
            for m in range(-j, j + 1, 2)
        )
        if check >= 1e-11:
            raise ArithmeticError("m-scheme and angular trace differ")
        e = se.one_s_pair_subset(tab.matrix_eV)
        row = dict(
            rms_fm=tab.rms_fm,
            max_m_error_F=check,
            states_eV=dict(zip(("K", "L2", "L3"), e, strict=True)),
            partial_KL2_eV=e[0] - e[1],
            partial_KL3_eV=e[0] - e[2],
        )
        if z in mixed.ION:
            r, s, p, u = mixed.ION[z]
            if tab.rms_fm != r:
                raise ValueError("different shell radii")
            diff = se.closed_core_trace(tab.f)[::2] - [s, p]
            bound = se.closed_core_trace(tab.uncertainty)[::2] + u
            row.update(
                li_error_F=diff.tolist(),
                li_bound_F=bound.tolist(),
                li_ok=bool(np.all(abs(diff) <= bound)),
            )
        out[str(z)] = row
    return out


def model(row):
    pair = row["pair_Ha"]

    def slopes(h):
        return (np.array(pair[str(h)]) - np.array(pair[str(-h)])) / (2 * h)

    fine = slopes(STEP / 2)
    extrap = (4 * fine - slopes(STEP)) / 3
    scale = (row["z"] * ALPHA) ** 3
    tangent = np.array(row["tangent_Ha"])
    traces = np.array([row["angular_F"][k] for k in ("-1", "-2")])
    return (
        extrap * HARTREE_EV,
        fine * HARTREE_EV,
        dict(
            delta_tangent_meV=1e3 * HARTREE_EV * np.max(abs(extrap - tangent)),
            delta_trace_F=np.max(
                abs(se.closed_core_trace(extrap / scale)[::2] - traces)
            ),
            delta_tangent_trace_F=np.max(
                abs(se.closed_core_trace(tangent / scale)[::2] - traces)
            ),
        ),
    )


def levels(matrix_eV):
    e, w = se.he_like_levels(matrix_eV)
    return dict(
        matrix_eV=matrix_eV.tolist(),
        levels_eV=e.tolist(),
        weights_p_half_yw=w.tolist(),
        lines_eV={name: e[i] - e[0] for name, i in LINES.items()},
    )


def assemble(z, inputs, dirac_eV, screened_eV):
    # Explicit allowlist excludes every control, including both 2el sums.
    terms = [np.asarray(dirac_eV), np.asarray(screened_eV)]
    for key in ("interaction", "qed_1", "vp", "two_photon", "qed_high", "recoil"):
        terms.append(np.asarray(inputs[key]))
    if (
        any(x.shape != (8,) for x in terms)
        or z not in GRID
        or inputs["z"] != z
        or inputs["rms_fm"] != GRID[z]
    ):
        raise ValueError("unsupported matrix block")
    return levels(np.sum(terms, axis=0))


def source_audit(z, x):
    tab = se.spherical_shell(z)
    scr = tab.matrix_eV
    two = scr + x["vp"] + np.array(x["two_photon"])
    tabulated = assemble(z, x, x["dirac"], scr)
    errors = {
        "se_IV": scr - x["se_check"],
        "two_IV": two - x["qed_2_iv_check"],
        "two_VI": two - x["qed_2_check"],
        "total_VI": np.array(tabulated["matrix_eV"]) - x["total_check"],
        "levels_VII": np.array(tabulated["levels_eV"]) + x["ionization_check"],
    }
    return dict(
        reconstructed=tabulated,
        max_error_meV={k: 1e3 * np.max(abs(v)) for k, v in errors.items()},
        point_minus_shell_F=(np.array(x["point_2022_F"]) - tab.f).tolist(),
    )


def score_grid(row, x):
    z = row["z"]
    tab = se.spherical_shell(z)
    if tab.rms_fm != row["rms_fm"] or row["ns"] not in NS:
        raise ValueError("wrong ion or grid")
    approx, fine, errors = model(row)
    d = np.array(row["dirac_eV"])
    errors.update(
        point_meV=row["point_error_meV"],
        dirac_meV=1e3 * np.max(abs(d - x["dirac"])),
        ls_Ha=row["ls_error_Ha"],
    )
    branches = {
        key: assemble(z, x, d, v)
        for key, v in (
            ("off", np.zeros(8)),
            ("model", approx),
            ("half_step", fine),
            ("bound", tab.matrix_eV),
        )
    }
    b = branches["bound"]
    errors.update(
        native_matrix_meV=1e3
        * np.max(abs(np.array(b["matrix_eV"]) - x["total_check"])),
        native_levels_meV=1e3
        * np.max(abs(np.array(b["levels_eV"]) + x["ionization_check"])),
        delta_half_meV=1e3
        * max(
            abs(branches["model"]["lines_eV"][k] - branches["half_step"]["lines_eV"][k])
            for k in LINES
        ),
    )
    f = approx / ((z * ALPHA) ** 3 * HARTREE_EV)
    delta = f - tab.f
    return dict(
        branches=branches,
        numerical=errors,
        model_F=f.tolist(),
        model_minus_bound_F=delta.tolist(),
        within_F_error=int(np.count_nonzero(abs(delta) <= tab.uncertainty)),
        model_eV=approx.tolist(),
        bound_eV=tab.matrix_eV.tolist(),
        delta_bound_off_meV={
            k: 1e3 * (b["lines_eV"][k] - branches["off"]["lines_eV"][k]) for k in LINES
        },
        delta_bound_model_meV={
            k: 1e3 * (b["lines_eV"][k] - branches["model"]["lines_eV"][k])
            for k in LINES
        },
    )


def line_scores(values):
    if values.keys() != EXPERIMENTS.keys() or not np.all(
        np.isfinite(list(values.values()))
    ):
        raise ValueError("incomplete experiment panel")
    errors = {k: values[k] - v[2] for k, v in EXPERIMENTS.items()}
    pulls = {k: e / EXPERIMENTS[k][3] for k, e in errors.items()}
    return dict(
        lines_eV=values,
        errors_meV={k: 1e3 * e for k, e in errors.items()},
        pulls=pulls,
        mae_meV=1e3 * np.mean(np.abs(list(errors.values()))),
        max_abs_meV=1e3 * max(map(abs, errors.values())),
        within_1u=int(sum(abs(t) <= 1 for t in pulls.values())),
        within_2u=int(sum(abs(t) <= 2 for t in pulls.values())),
        ar_w_minus_z_eV=values["Ar_w"] - values["Ar_z"],
        ar_w_minus_z_error_meV=1e3 * (errors["Ar_w"] - errors["Ar_z"]),
    )


def report(inputs, raw):
    expected = [(z, n) for z in GRID for n in NS]
    if [(r["z"], r["ns"]) for r in raw] != expected:
        raise ValueError("incomplete or duplicated radial solve")
    scores = {f"{r['z']}_{r['ns']}": score_grid(r, inputs[str(r["z"])]) for r in raw}
    source = {str(z): source_audit(z, inputs[str(z)]) for z in GRID}
    counts = sum(v["within_F_error"] for k, v in scores.items() if k.endswith("_160"))
    panel = {}
    for branch in ("off", "model", "bound"):
        panel[branch] = line_scores(
            {
                k: scores[f"{z}_160"]["branches"][branch]["lines_eV"][line]
                for k, (z, line, *_) in EXPERIMENTS.items()
            }
        )
    panel["external"] = line_scores(EXTERNAL)
    panel["table"] = line_scores(
        {
            k: source[str(z)]["reconstructed"]["lines_eV"][line]
            for k, (z, line, *_) in EXPERIMENTS.items()
        }
    )
    delta = 1e3 * max(
        abs(
            scores[f"{z}_120"]["branches"][b]["lines_eV"][line]
            - scores[f"{z}_160"]["branches"][b]["lines_eV"][line]
        )
        for z in GRID
        for b in ("off", "model", "bound")
        for line in LINES
    )
    maxerr = {
        k: max(v["numerical"][k] for v in scores.values())
        for k in scores["16_120"]["numerical"]
    }
    maxerr["ns_meV"] = delta
    checks = pair_audit()
    gates = dict(
        source=all(max(v["max_error_meV"].values()) < 0.5 for v in source.values()),
        native=max(
            maxerr[k] for k in ("dirac_meV", "native_matrix_meV", "native_levels_meV")
        )
        < 0.5,
        point=maxerr["point_meV"] < 0.01,
        numerical=max(
            maxerr[k] for k in ("ns_meV", "delta_tangent_meV", "delta_half_meV")
        )
        < 0.05
        and maxerr["delta_trace_F"] < 1e-5
        and maxerr["delta_tangent_trace_F"] < 1e-5
        and maxerr["ls_Ha"] < 1e-10
        and all(
            v["residual_Ha"] < 1e-6 and v["retained"] > 0.99 and v["gram"] < 1e-7
            for r in raw
            for v in r["stationary"].values()
        ),
        lithium=all(checks[str(z)]["li_ok"] for z in mixed.ION),
        model=counts == 16,
        experiment=panel["bound"]["within_1u"] == len(EXPERIMENTS)
        and panel["bound"]["mae_meV"]
        < min(panel[b]["mae_meV"] for b in ("off", "model")),
    )
    cross = ar_crosscheck(
        inputs["18"], next(r for r in raw if r["z"] == 18 and r["ns"] == 160)
    )
    return dict(
        ar_2018=cross,
        gates={k: bool(v) for k, v in gates.items()},
        model_pass_count=counts,
        max_numerical=maxerr,
        panel=panel,
        ar_z_2022_eV=4120.66636 - 1016.517087,
        source_check=source,
        partial_KL=checks,
        grids=scores,
    )


def line_change(a, b):
    """Exact attribution between differently mixed branches, in meV.

    Contract each signed component difference between the old and new
    eigenvectors and divide by their overlap. Subtract the ground-state
    change component by component, removing the common threshold shift.
    """
    if a.keys() != b.keys():
        raise ValueError("inconsistent components")

    def odd(v):
        return np.array([[v[4], v[7]], [v[7], v[5]]])

    x, y = sum(a.values()), sum(b.values())
    _, u = np.linalg.eigh(odd(x))
    _, v = np.linalg.eigh(odd(y))
    w = np.sum(u * v, axis=0)
    if min(abs(w)) < 0.99:
        raise ValueError("unmatched odd-J=1 branch")
    out = {}
    for k in a:
        d = b[k] - a[k]
        m = {l: d[i] for l, i in LINES.items()}
        m["y"], m["w"] = np.diag(u.T @ odd(d) @ v) / w
        out[k] = {l: 1e3 * (t - d[0]) for l, t in m.items()}
    before, after = levels(x), levels(y)
    check = max(
        abs(
            sum(terms[l] for terms in out.values())
            - 1e3 * (after["lines_eV"][l] - before["lines_eV"][l])
        )
        for l in LINES
    )
    if check >= 1e-7:
        raise ArithmeticError("line decomposition does not close")
    return dict(components_meV=out, closure_meV=check, overlap_squared=(w**2).tolist())


def ar_crosscheck(x, radial):
    rows = x["table_2018"]
    lines = {}
    for k, m in rows.items():
        total = np.array(m)[:, :7].sum(axis=1)
        if max(abs(total - np.array(m)[:, 7])) > 0.0005:
            raise ValueError("2018 Table I reconstruction")
        # These are two-electron binding energies, not H-like thresholds.
        lines[k] = levels(total)["lines_eV"]
    d, i1, i2, i3, q1, scr, rec, _ = np.array(rows["Coulomb"]).T
    old = dict(
        dirac=np.array(radial["dirac_eV"]),
        interaction=np.array(x["interaction"]) + x["two_photon"],
        independent=np.array(x["qed_1"]),
        screening=se.spherical_shell(18).matrix_eV + x["vp"],
        recoil=np.array(x["recoil"]),
        higher=np.array(x["qed_high"]),
    )
    new = dict(
        dirac=d,
        interaction=i1 + i2 + i3,
        independent=q1,
        screening=scr,
        recoil=rec,
        higher=np.zeros(8),
    )
    return dict(
        lines_eV=lines,
        screened_SE_VP_difference_meV=(1e3 * (scr - old["screening"])).tolist(),
        one_s_dirac_difference_meV=1e3 * (d[0] / 2 - old["dirac"][0]),
        **line_change(old, new),
    )


def fingerprints():
    base = ROOT / "src/atomx"
    paths = [
        Path(__file__).resolve(),
        Path(mixed.__file__).resolve(),
        Path(se.__file__).resolve(),
        *[
            base / n
            for n in (
                "constants.py",
                "potentials/nuclear.py",
                "angular/csf_hamiltonian.py",
                "angular/clebsch.py",
                "angular/wigner.py",
                "physics/csf/matrix.py",
                "physics/csf/retardation.py",
                "physics/csf/breit_ci.py",
                "config/csf.py",
                "numerics/bspline/basis.py",
                "numerics/bspline/dirac_assembly.py",
                "numerics/bspline/knots.py",
                "numerics/bspline/convol.py",
                "properties/transitions/kl_magnetic.py",
                "properties/transitions/kl_mixed.py",
                "corrections/qedmod/shabaev.py",
                "corrections/dbsr_breit.py",
                "methods/mbpt.py",
                "methods/rpa.py",
            )
        ],
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def run(folder=None, replay=False):
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    start, cpu, load = time.perf_counter(), time.process_time(), os.getloadavg()
    frozen = (
        json.loads((HERE / "qed.json").read_text())
        if replay or folder is None
        else None
    )
    inputs = read_inputs(folder) if folder else frozen["inputs"]
    if digest(inputs) != INPUT_DIGEST:
        raise ValueError("source tables do not match the frozen panel")
    if not replay:
        raw = [calculate(z, n) for z in GRID for n in NS]
    else:
        if inputs != frozen["inputs"] or fingerprints() != frozen["source_sha256"]:
            raise ValueError("source or input changed")
        raw = frozen["raw"]
        if digest(raw) != frozen["raw_sha256"] or digest(EXPERIMENTS) != digest(
            frozen["experiments"]
        ):
            raise ValueError("altered radial or experimental data")
    calculation = report(inputs, raw)
    if replay and digest(calculation) != digest(frozen["report"]):
        raise ValueError("rescoring differs from archive")
    child_end = resource.getrusage(resource.RUSAGE_CHILDREN)
    import sys

    import scipy

    return dict(
        base="b9bad44f",
        source_sha256=fingerprints(),
        pdf_sha256=PDFS,
        experiment_columns=["Z", "line", "energy_eV", "u_eV", "source", "location"],
        experiments=EXPERIMENTS,
        inputs=inputs,
        inputs_sha256=digest(inputs),
        order=se.ORDER,
        raw=raw,
        raw_sha256=digest(raw),
        report=calculation,
        elapsed=dict(
            seconds=time.perf_counter() - start,
            cpu_s=time.process_time() - cpu,
            pdf_cpu_s=(child_end.ru_utime + child_end.ru_stime)
            - (child.ru_utime + child.ru_stime),
            peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            load_start=load,
            load_end=os.getloadavg(),
            affinity=sorted(os.sched_getaffinity(0)),
            python=sys.version.split()[0],
            numpy=np.__version__,
            scipy=scipy.__version__,
            threads={
                k: os.getenv(k)
                for k in (
                    "OPENBLAS_NUM_THREADS",
                    "OMP_NUM_THREADS",
                    "NUMBA_NUM_THREADS",
                    "MKL_NUM_THREADS",
                )
            },
            parsed_pdfs=bool(folder),
            replay=replay,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path)
    out = parser.add_mutually_exclusive_group()
    out.add_argument("--output", type=Path)
    out.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    result = run(args.pdf_dir, args.replay)
    if args.output:
        args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(result["inputs_sha256"], result["report"]["gates"], result["elapsed"])
