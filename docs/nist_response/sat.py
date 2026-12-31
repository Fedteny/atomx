"""Ca Kα multiroot benchmark. Run as python -m docs.nist_response.sat."""

import hashlib
import json
import os
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

from atomx.angular import csf_hamiltonian as angular
from atomx.methods import mbpt
from docs.nist_next import ca
from docs.nist_next.ca import EV, SHELL_D, VALENCE, breit, kl

HERE = Path(__file__).resolve().parent
FIXTURES = {
    "nist_next/ca": "23dc80ed4e3067dcd06ffbd94169bdfc21f459ae413b6e5c2a23e58c2d414a02",
    "nist_p0/complete": "09fee0483a2e5a42e19c805797f806592cd17a3bc3f82c49cf80456285218719",
    "nist_p0/comparison": "fdc7b14f870c89156024b43286733ddf3742255f93bc41b7d1b981dacc14ad8e",
    "non_xas/nist": "e409ed54943cb69aa22f017a7ad1cef25d4ffbf2a7d0d21e2e9304d210892bce",
}


def fixture(name):
    raw = (HERE.parent / (name + ".json")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != FIXTURES[name]:
        raise ValueError("changed reference " + name)
    return json.loads(raw)


def continuum(result, cache, ns):
    """Positive-energy and open channels only, partitioned by donor identity."""
    se = kl.se
    # s/p donors and s/p holes only. l(r) <= 1 + 1 + 1 = 3.
    stacks, gram = ca.virt(result, 3, cache)
    raw = result.orbitals_by_subshell()
    shells = {
        s.label: se._Shell(
            *raw[s.n, s.kappa][:2], s.kappa, result.orbital_energies[s.label]
        )
        for s in result.subshells
    }
    states = list(shells.values())
    tag = "unclipped" if ns == 200 else "previous_ns"
    ref = fixture("nist_p0/complete")["cases"]["Ca"][tag]
    out = {}
    for key, label in kl.LABELS.items():
        h = shells[label]
        tables = se._tables(h, states, stacks, result._bsp_data, cache)
        rows = []
        start = 0
        for r, (_, _, e) in stacks.items():
            col = slice(start, start + len(e))
            start += len(e)
            for ib, ic in combinations_with_replacement(range(len(states)), 2):
                b, c = states[ib], states[ic]
                threshold = b.e + c.e - h.e
                if threshold <= 0:
                    continue
                direct = {
                    k: tables[ic, k][ib, col]
                    for k in mbpt._allowed_k_range(b.k, h.k)
                    if k in mbpt._allowed_k_range(c.k, r)
                }
                exchange = {
                    k: tables[ib, k][ic, col]
                    for k in mbpt._allowed_k_range(c.k, h.k)
                    if k in mbpt._allowed_k_range(b.k, r)
                }
                if not direct and not exchange:
                    continue
                w = se._weights(b.k, c.k, h.k, r, direct, exchange, ib == ic)
                if not np.any(w):
                    continue
                pos = e > 0
                pv, gamma = se.box_pv(e[pos], w[pos], threshold)
                donors = [list(shells)[i] for i in (ib, ic)]
                rows.append(
                    dict(
                        donors=donors,
                        kappa=r,
                        threshold_Ha=threshold,
                        retained=VALENCE["Ca"] not in donors,
                        shift_eV=-pv * EV,
                        width_eV=gamma * EV,
                    )
                )
        previous = ref["terms_Ha"][key]

        def sums(data):
            return np.array([sum(x[k] for x in data) for k in ("shift_eV", "width_eV")])

        diff = sums(rows) - EV * np.array([-previous["open_pv"], previous["width"]])
        if not np.max(abs(diff)) < 1e-8 or len(rows) != previous["channels"]:
            raise ArithmeticError(f"continuum replay failed {key}: {diff}, {len(rows)}")
        shift, width = sums([d for d in rows if d["retained"]])
        out[key] = dict(
            shift_eV=shift,
            width_eV=width,
            all_replay_max_eV=max(abs(diff)),
            channels=rows,
        )
    return dict(gram=gram, holes=out)


def active_space(r, hole, cache, ref):
    """Rebuild the matrices of ca_edges.active_ci, retaining signed eigenvectors."""
    from types import SimpleNamespace

    from atomx.config.csf import enumerate_jj_csfs
    from atomx.physics.csf import matrix

    core = [s for s in r.subshells if s.label != VALENCE["Ca"]]
    if sum(s.occupation for s in core) != 17 or any(s.kappa in SHELL_D for s in core):
        raise ValueError("expected 17 frozen core electrons without d shells")
    ws = r._bsp_data
    density = SimpleNamespace(
        _bsp_data=ws,
        Z=r.Z,
        subshells=core,
        orbitals_raw=r.orbitals_raw,
        _nuclear_potential=r._nuclear_potential,
    )
    fields = mbpt._build_closed_shell_focks(
        density, SHELL_D, cache=cache, potential_mode="VN", factored_exchange=True
    )
    roots = {}
    waves = {key: item[:2] for key, item in r.orbitals_by_subshell().items()}
    for k, (h, s) in fields.items():
        _, v = mbpt._virtual_basis_from_fock(r, k, h, s, None, True)
        roots[str(k)] = [e for p, q, e in v[:3]]
        for n, (p, q, _e) in enumerate(v[:3], 3):
            waves[n, k] = p, q
    prefix = breit.breit_ci.configuration_string_of(core)
    target = breit.HOLES[hole]
    csfs = [breit.csf_for(r.subshells, hole)]
    sizes = []
    for n in (3, 4, 5):
        additions = [f"4s1 {n}d1", f"{n}d2"] + [f"{j}d1 {n}d1" for j in range(3, n)]
        for add in additions:
            csfs.extend(
                c
                for c in enumerate_jj_csfs(prefix + " " + add)
                if (c.total_J2, c.parity) == target
            )
        sizes.append(len(csfs))
    h = matrix.build_ci_matrix(
        csfs,
        waves,
        None,
        ws,
        r.Z,
        ws["ns"],
        nuclear_potential=r._nuclear_potential,
        convol_cache=cache,
    )
    matrix._reset_memo()
    ledger = ref["absolute_Ha"]
    err = abs(h[0, 0] - ledger["DF"])
    if not err < 1e-8 or not np.max(abs(h - h.T)) < 1e-10:
        raise ArithmeticError("CI diagonal/symmetry")
    h = EV * (h - h[0, 0] * np.eye(len(h)))
    replay = []
    for size, block in zip(sizes, ref["ci"]["blocks"], strict=True):
        e, v = np.linalg.eigh(h[:size, :size] / EV)
        delta = max(
            np.max(abs(e * EV - block["levels_eV"])),
            np.max(abs(v[0] ** 2 - block["strength"])),
        )
        if not delta < 1e-8:
            raise ArithmeticError(f"CI replay {hole} {delta}")
        replay.append(delta)
    signatures = [angular.csf_signature(c) for c in csfs]
    labels = []
    for c in csfs:
        vacancies = [
            h
            for h, label in kl.LABELS.items()
            for s in c.subshells
            if s.label == label and s.occupation == 2 * abs(s.kappa) - 1
        ]
        if len(vacancies) != 1:
            raise ArithmeticError("expected one definite core vacancy")
        labels.extend(vacancies)
    return dict(
        waves=waves,
        signatures=signatures,
        H=h,
        labels=labels,
        info=dict(
            sizes=sizes,
            replay=replay,
            roots_Ha=roots,
            diagonal_Ha=err,
            ledger_Ha=ledger,
        ),
    )


def grid_hash(ws):
    """An orbital snapshot only makes sense on its original radial metric."""
    digest = hashlib.sha256()
    for key in ("ns", "ks", "ksp", "ksq", "t", "tp", "gr", "grw", "bsp_p", "bsp_q"):
        value = np.ascontiguousarray(ws[key])
        digest.update(str((key, value.dtype.str, value.shape)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def build(ns, hole):
    start = time.perf_counter()
    ref = fixture("nist_next/ca")["cases"]["Ca"][str(ns)]["parent"][hole]
    result, row = ca.state("Ca", ns, hole, False)
    if row["spinor_sha256"] != ref["spinor_sha256"]:
        raise ArithmeticError("bound spinor mismatch " + hole)
    cache = kl.se.ConvolCache(result._bsp_data)
    try:
        if hole == "neutral":
            data = dict(info=continuum(result, cache, ns))
        else:
            data = active_space(result, hole, cache, ref)
    finally:
        cache.release_shared_banks()
    if hole == "K":
        data["ws"] = result._bsp_data
    data["info"].update(
        spinor_sha256=row["spinor_sha256"],
        grid_sha256=grid_hash(result._bsp_data),
        seconds=time.perf_counter() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return data


def make_e1(initial, final, center):
    """Tabulate signed radial functions only. Preserve each actual line frequency."""
    from functools import cache

    from numpy.polynomial import chebyshev as cheb

    from atomx.methods.dirac_fock import _orbital_overlap
    from atomx.properties.transitions import kl_satellites as sat
    from atomx.properties.transitions.multipole import radial_eL

    start = time.perf_counter()
    bra, ket = final["signatures"], initial["signatures"]
    ws = initial["ws"]
    if (
        not grid_hash(ws)
        == initial["info"]["grid_sha256"]
        == final["info"]["grid_sha256"]
    ):
        raise ValueError("upper and lower basis or quadrature mismatch")

    @cache
    def overlap(a, b):
        return _orbital_overlap(*final["waves"][a], *initial["waves"][b], ws)

    coef = sat.e1_coefficients(bra, ket, overlap)
    block_time = time.perf_counter() - start
    checks = []
    for f, i in ((0, 0), (1, 1), (len(bra) - 1, len(ket) - 1)):
        slow = angular.nonorthogonal_tensor_terms(bra[f], ket[i], 1, overlap)
        direct = {(a, b): v * sat.angular_eL(b[1], a[1], 1) for a, b, v in slow}
        checks.append(
            max(
                abs(direct.get(pair, 0) - (coef[pair][f, i] if pair in coef else 0))
                for pair in set(direct) | set(coef)
            )
        )
    deg = 16
    nodes = cheb.chebpts1(deg + 1)
    width = 80.0
    errors = []
    polynomial = []
    for a, b in coef:

        def sample(t, a=a, b=b):
            return radial_eL(
                *initial["waves"][b],
                *final["waves"][a],
                ws,
                1,
                kappa_i=b[1],
                kappa_f=a[1],
                omega=-(center + width * t) / EV,
            )

        poly = cheb.chebfit(nodes, [sample(x) for x in nodes], deg)
        errors.extend(
            abs(sample(x) - cheb.chebval(x, poly)) for x in cheb.chebpts2(deg + 2)
        )
        polynomial.append(poly)
    if not max(checks + errors) < 1e-8:
        raise ArithmeticError("tensor or radial interpolation mismatch")
    info = dict(
        pairs=len(coef),
        cofactor_max=max(checks),
        radial_max=max(errors),
        center_eV=center,
        halfwidth_eV=width,
        degree=deg,
        blocked_seconds=block_time,
        all_seconds=time.perf_counter() - start,
    )
    return dict(
        matrix=np.array(list(coef.values())), radial=np.array(polynomial), info=info
    )


def energies(s):
    return {h: sum(s[h]["info"]["ledger_Ha"].values()) * EV for h in kl.LABELS}


def zero_order(s):
    a = energies(s)
    return {h: a["K"] - a[h] for h in ("L2", "L3")}


def solve_sector(s, key, depth, pv):
    """Energy zero at the corrected DF K vacancy before the continuum shift."""
    state = s[key]
    n = 1 if depth == 0 else state["info"]["sizes"][depth - 1]
    labels = np.array(state["labels"][:n])
    channels = s["neutral"]["info"]["holes"]
    width = np.array([channels[a]["width_eV"] for a in labels])
    offset = {}
    for a in kl.LABELS:
        ledger = s[a]["info"]["ledger_Ha"]
        offset[a] = sum(x for k, x in ledger.items() if k != "DF") * EV
        if pv:
            offset[a] += channels[a]["shift_eV"]
    h = state["H"][:n, :n] + np.diag([offset[a] for a in labels])
    e, v = np.linalg.eigh(h)
    v *= np.sign(v[np.argmax(abs(v), axis=0), np.arange(n)])
    if not np.max(abs(h @ v - v * e)) < 1e-9:
        raise ArithmeticError("CI residual")
    e += state["info"]["ledger_Ha"]["DF"] * EV - energies(s)["K"]
    return e, v, v.T @ (width[:, None] * v), labels


def moments(m, v, u, photon):
    """Retarded E1 and the phase-discarding control at exactly the same energies."""
    from itertools import product

    from numpy.polynomial.chebyshev import chebval

    x = (photon - m["info"]["center_eV"]) / m["info"]["halfwidth_eV"]
    if not np.max(abs(x)) <= 1:
        raise ArithmeticError("outside radial interval")
    # For each Chebyshev order, transform a single complete CSF matrix.
    d = np.einsum("kt,kfi->tfi", m["radial"], m["matrix"][:, : len(v), : len(u)])
    transformed = v.T @ d @ u
    amp = chebval(x, transformed, tensor=False)
    fixed = chebval(0.0, d)
    closure = abs(np.linalg.norm(fixed) ** 2 - np.linalg.norm(v.T @ fixed @ u) ** 2)
    if not closure < 1e-8:
        raise ArithmeticError("E1 rotation closure")
    # T_j T_k = (T_(j+k) + T_|j-k|)/2. Square BEFORE mixing only for
    # the ablation that deliberately destroys CSF phase interference.
    square = np.zeros((2 * len(d) - 1, len(v), len(u)))
    for j, k in product(range(len(d)), repeat=2):
        term = 0.5 * d[j] * d[k]
        square[j + k] += term
        square[abs(j - k)] += term
    control = chebval(x, (v**2).T @ square @ (u**2), tensor=False)
    if control.min() < -1e-14:
        raise ArithmeticError("negative squared amplitude")
    return amp, np.sqrt(np.maximum(control, 0)), closure


def response(poles, windows):
    """Strict interior peaks. Keep all secondary local maxima in the same windows."""
    from scipy.optimize import minimize_scalar

    from atomx.properties.transitions.kl_satellites import density

    z, r = (np.concatenate([pair[j].ravel() for pair in poles]) for j in (0, 1))
    grid = np.linspace(
        windows[0], windows[2], int(np.ceil((windows[2] - windows[0]) / 0.01)) + 1
    )
    y = density(grid, z, r)
    if not np.isfinite(y).all() or y.min() < 0:
        raise ArithmeticError("nonpositive spectrum")
    peaks = []
    for j in np.flatnonzero((y[1:-1] > y[2:]) & (y[1:-1] > y[:-2])) + 1:
        peak = minimize_scalar(
            lambda t, x=grid[j]: -float(density(x + t, z, r)),
            bounds=(-0.01, 0.01),
            method="bounded",
            options={"xatol": 1e-10},
        )
        if not peak.success:
            raise ArithmeticError("peak refinement failed")
        peaks.append(dict(energy_eV=grid[j] + peak.x, height=-peak.fun))
    lines = {}
    for key, (lo, hi) in zip(
        ("KL2", "KL3"), zip(windows[:-1], windows[1:], strict=True), strict=True
    ):
        pool = [p for p in peaks if lo < p["energy_eV"] < hi]
        if pool:
            lines[key] = max(pool, key=lambda p: p["height"])["energy_eV"]
    return dict(predicted_peaks_eV=lines, peaks=peaks, area_s=r.sum().real), y


def lifetime(branches, prep, gu, u, windows, reference):
    """Partial radiative lifetime, conditional on the active Ca model."""
    from atomx.constants import AU_TIME_S
    from atomx.properties.transitions import kl_satellites as sat

    hbar = EV * AU_TIME_S
    width = hbar * sum(np.sum(amplitude**2, axis=0) for f, gf, amplitude in branches)
    lifetime_s = hbar / (gu + width)
    poles = [
        sat.emission_poles(u, f, gu + width, gf, amplitude * np.sqrt(prep * lifetime_s))
        for f, gf, amplitude in branches
    ]
    curve, _ = response(poles, windows)
    area = curve.pop("area_s")
    direct = prep @ (width / (gu + width))
    if not (0 < area < 1 and abs(area - direct) < 1e-8):
        raise ArithmeticError("partial branching ratio failed")
    shifts = {
        k: e - reference[k]
        for k, e in curve["predicted_peaks_eV"].items()
        if k in reference
    }
    return dict(
        curve=curve,
        yield_integral=area,
        yield_direct=direct,
        width_eV=width.tolist(),
        lifetime_s=lifetime_s.tolist(),
        peak_shifts_eV=shifts,
        stable=len(shifts) == 2 and all(abs(x) < 0.01 for x in shifts.values()),
    )


def evaluate(s, m, depth, pv, windows, retain):
    from atomx.properties.transitions import kl_satellites as sat
    from atomx.properties.transitions.rates import einstein_A_eL

    u, vi, gu, _ = solve_sector(s, "K", depth, pv)
    prep = vi[0] ** 2
    if (
        not abs(prep.sum() - 1) < 1e-10
        or np.max(abs(gu - gu[0, 0] * np.eye(len(gu)))) > 1e-10
    ):
        raise ArithmeticError("invalid K preparation or scalar damping")
    gu = np.diag(gu)
    curves = {name: [] for name in ("signed", "secular", "no_E1_cross")}
    branches = []
    out = dict(upper_eV=u.tolist(), preparation=prep.tolist(), lower={})
    for h in ("L2", "L3"):
        f, vf, gf, labels = solve_sector(s, h, depth, pv)
        photon = u[None, :] - f[:, None]
        amp, control, closure = moments(m[h], vf, vi, photon)
        photon_factor = einstein_A_eL(1.0, 1.0, 1, 1) * (photon / EV) ** 3
        branches.append((f, gf, amp * np.sqrt(photon_factor)))
        source = np.sqrt(prep[None, :] * photon_factor)
        d = source * amp
        secular = np.diag(np.diag(gf))
        curves["secular"].append(sat.emission_poles(u, f, gu, secular, d))
        curves["no_E1_cross"].append(
            sat.emission_poles(u, f, gu, secular, source * control)
        )
        poles = sat.emission_poles(u, f, gu, gf, d)
        curves["signed"].append(poles)
        # Compare non-Hermitian residues to direct full-matrix inversions.
        checks = []
        for x in (windows[1], m[h]["info"]["center_eV"]):
            direct = sum(
                d[:, i]
                @ np.linalg.solve(
                    np.diag(x - e + f + 0.5j * gu[i]) + 0.5j * gf, d[:, i]
                )
                for i, e in enumerate(u)
            )
            y = -direct.imag / np.pi
            checks.append(abs(sat.density(x, *poles) / y - 1))
        if not max(checks) < 1e-8:
            raise ArithmeticError("residue reconstruction")
        rate = d * d
        block = dict(
            J2=breit.HOLES[h][0],
            coherent_area_s=rate.sum(),
            closure=closure,
            width_offdiag_eV=np.max(abs(gf - secular)),
            direct_relative=max(checks),
            brightest_lower_upper=list(
                map(int, np.unravel_index(np.argmax(rate), rate.shape))
            ),
            brightest_fraction=rate.max() / rate.sum(),
            parent_fraction=rate[np.argmax(vf[0] ** 2), np.argmax(prep)] / rate.sum(),
            parent_lower_upper=[int(np.argmax(vf[0] ** 2)), int(np.argmax(prep))],
            parent_eV=photon[np.argmax(vf[0] ** 2), np.argmax(prep)],
            E1_rate_change_L1=np.sum(abs(rate - (source * control) ** 2)) / rate.sum(),
        )
        if retain:
            block.update(
                lower_eV=f.tolist(),
                e1_au=amp.tolist(),
                L2_projector_rows=vf[labels == "L2"].tolist(),
                lower_reference_weight=(vf[0] ** 2).tolist(),
            )
        out["lower"][h] = block
    curves_out = {}
    for key, data in curves.items():
        curves_out[key], values = response(data, windows)
        if key == "signed":
            signed = values
        curves_out[key]["max_abs_over_full_peak"] = np.max(
            abs(values - signed)
        ) / np.max(signed)
    out["curves"] = curves_out
    if depth == 3 and pv:
        out["partial_lifetime"] = lifetime(
            branches, prep, gu, u, windows, curves_out["signed"]["predicted_peaks_eV"]
        )
    return out


def benchmark(s, ns, windows):
    start = time.perf_counter()
    z = zero_order(s)
    m = {h: make_e1(s["K"], s[h], e) for h, e in z.items()}
    data = {
        str(depth): evaluate(s, m, depth, True, windows, ns == 200 and depth == 3)
        for depth in range(4)
    }
    data["no_pv"] = evaluate(s, m, 3, False, windows, False)
    return dict(
        states={h: d["info"] for h, d in s.items()},
        zero_order_eV=z,
        angular={h: d["info"] for h, d in m.items()},
        spaces=data,
        spectrum_seconds=time.perf_counter() - start,
    )


def windows_from_reference():
    p = fixture("nist_next/ca")["cases"]["Ca"]["200"]["parent"]
    e = {h: sum(p[h]["absolute_Ha"].values()) * EV for h in kl.LABELS}
    a, b = e["K"] - e["L2"], e["K"] - e["L3"]
    return (a - 2 * (b - a), (a + b) / 2, b + 2 * (b - a))


def line_score(lines, direct):
    if not all(k in lines for k in ("KL2", "KL3")):
        return {"resolved": False}

    def values(d):
        a, b = d["KL2"], d["KL3"]
        return dict(KL2=a, KL3=b, splitting=b - a, centroid=(a + 2 * b) / 3)

    calc, ref = values(lines), values(direct)
    errors = {k: calc[k] - ref[k] for k in ref}
    return dict(
        resolved=True,
        energy_eV=calc,
        errors_eV=errors,
        mae_eV=(abs(errors["KL2"]) + abs(errors["KL3"])) / 2,
    )


def score(cases):
    nist = fixture("non_xas/nist")["Ca"]
    direct = {k: v["direct_eV"] for k, v in nist["lines"].items()}
    standard = {k: v["theory_eV"] for k, v in nist["lines"].items()}
    old = fixture("nist_p0/comparison")["energies_eV"]["unclipped"]["Ca"]
    relaxed = fixture("nist_next/ca")["score"]["energies_eV"]["unclipped"]["Ca"]
    rows = dict(NIST=standard, previous=old, relaxed=relaxed)
    for ns, case in cases.items():
        for dep, d in case["spaces"].items():
            for mode, curve in d["curves"].items():
                rows[f"{ns}_{dep}_{mode}"] = curve["predicted_peaks_eV"]
    scores = {k: line_score(v, direct) for k, v in rows.items()}
    main = scores["200_3_signed"]
    checks = ("160_3_signed", "200_2_signed")
    shifts = {
        key: {
            k: main["energy_eV"][k] - scores[key]["energy_eV"][k]
            for k in ("KL2", "KL3")
        }
        for key in checks
        if main["resolved"] and scores[key]["resolved"]
    }
    stable = len(shifts) == len(checks) and all(
        abs(x) < 0.01 for d in shifts.values() for x in d.values()
    )
    passed = main["resolved"] and all(
        abs(main["errors_eV"][k]) < abs(scores[ref]["errors_eV"][k])
        for k in ("KL2", "KL3", "splitting")
        for ref in ("previous", "NIST")
    )
    return dict(
        nist=nist,
        scores=scores,
        last_changes_eV=shifts,
        stable=stable,
        better=passed,
        accepted=stable and passed,
    )


def sources():
    from atomx.physics.csf import matrix
    from atomx.properties.transitions import angular as tp_angular
    from atomx.properties.transitions import kl_satellites, multipole, rates

    files = [Path(__file__).resolve()] + [
        Path(m.__file__).resolve()
        for m in (angular, matrix, kl_satellites, multipole, rates, tp_angular)
    ]
    return ca.sources() | {
        str(p.relative_to(ca.xes.ROOT)): ca.xes.digest(p) for p in files
    }


def run():
    start = time.perf_counter()
    before = sources()
    if any(
        os.environ.get(key) != "1"
        for key in (
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "NUMBA_NUM_THREADS",
        )
    ):
        raise ValueError(
            "pin BLAS, OMP and numba to one thread before launching the pool"
        )
    load = os.getloadavg()[0]
    windows = windows_from_reference()
    cases = {}
    with ProcessPoolExecutor(max_workers=4) as workers:
        tasks = {
            ns: {h: workers.submit(build, ns, h) for h in ("K", "L2", "L3", "neutral")}
            for ns in (160, 200)
        }
        snapshots = {
            ns: {h: f.result() for h, f in batch.items()} for ns, batch in tasks.items()
        }
    bound = time.perf_counter() - start
    for ns, states in snapshots.items():
        cases[str(ns)] = benchmark(states, ns, windows)
    results = score(cases)
    if before != sources():
        raise RuntimeError("source drift during replay")
    timing = dict(
        workers=4,
        affinity=sorted(os.sched_getaffinity(0)),
        worker_pool_wall_s=bound,
        load_1min=[load, os.getloadavg()[0]],
        elapsed_s=time.perf_counter() - start,
        process_cpu_s=sum(os.times()[:4]),
        main_peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        worker_max_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )
    timing["rss_bound_MiB"] = (
        4 * timing["worker_max_KiB"] + timing["main_peak_KiB"]
    ) / 1024
    return dict(
        sources=before,
        fixtures=FIXTURES,
        HARTREE_EV=EV,
        windows_eV=windows,
        timing=timing,
        cases=cases,
        validation=results,
    )


if __name__ == "__main__":
    result = run()
    print(result["timing"], flush=True)
    print(result["validation"]["scores"]["200_3_signed"], flush=True)
    (HERE / "sat.json").write_text(json.dumps(result, allow_nan=False, indent=1) + "\n")
