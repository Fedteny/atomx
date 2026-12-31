"""Ca Kα and Kβ under joint decays, with archived E1 and open-channel controls."""

import hashlib
import json
import os
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from atomx.config.csf import enumerate_jj_csfs
from atomx.constants import AU_TIME_S
from atomx.methods import compact_poles as cp
from atomx.methods import mbpt
from atomx.physics.csf import matrix
from docs.nist_next.ca import EV, SHELL_D, breit, kl
from docs.nist_response import sat

HERE = Path(__file__).resolve().parent
PREVIOUS = "6b1602b39abbca79113470d0bc38b64f0d61e24a0dac53d3ca29858ced5f061f"
LABELS = dict(kl.LABELS, L1="2s1/2", M1="3s1/2", M2="3p1/2", M3="3p3/2", N1="4s1/2")
# Every J block at fixed n,l includes both possible j holes.
BLOCKS = {
    "K": ("K", [1]),
    "L1": ("T", [1, 3]),
    "L2": ("L", [1]),
    "L3": ("L", [3, 5, 7, 9]),
    "M1": ("S", [1, 3, 5, 7, 9]),
    "M2": ("M", [1]),
    "M3": ("M", [3, 5, 7, 9, 11]),
    "N1": ("V", [1, 3, 5]),
}


def previous():
    path = Path(sat.__file__).with_suffix(".json")
    if hashlib.sha256(path.read_bytes()).hexdigest() != PREVIOUS:
        raise ValueError("previous Ca archive changed")
    return json.loads(path.read_bytes())


def post(r):
    """Same finite transverse, Shabaev, VP, WK and recoil operators as the KL ledger."""
    from atomx.corrections.qed import compute_vp_energy, compute_wk_vp_energy
    from atomx.corrections.qedmod import get_backend
    from atomx.radial_state import native_radial_state

    native = native_radial_state(r)
    work = native.correction_workspace()
    occ = list(native.occupied)
    shells = r.subshells
    ws = r._bsp_data
    waves = {key: item[:2] for key, item in r.orbitals_by_subshell().items()}
    eps = {(s.n, s.kappa): r.orbital_energies[s.label] for s in shells}
    args = waves, ws, r.Z, ws["ns"]
    cfg = [kl.JJConfig(shells, 1.0)]
    orbitals = [(*waves[s.n, s.kappa], s.occupation, s.kappa, s.label) for s in shells]
    momentum = breit.recoil.recoil_radial_matrix(
        [(*x[:2], x[3]) for x in orbitals], ws, r.Z
    )
    mass = 40 * breit.U_ME
    return dict(
        DF=r.total_energy,
        finite_Breit=breit.breit_ci.breit_configuration_average(
            *args, cfg, orbital_energies=eps
        ),
        SE=get_backend("shabaev").compute(occ, work, r.Z).E_SE,
        VP=compute_vp_energy(occ, work, r.Z),
        WK=compute_wk_vp_energy(occ, work, r.Z, method="fmn"),
        nms=sum(s.occupation * momentum[i, i] for i, s in enumerate(shells)) / mass,
        sms=breit.specific_recoil.configuration_average_recoil(
            orbitals, ws, Z=r.Z, jj_configs=cfg
        )
        / mass,
    )


def vacancy(ns, h):
    z, m, c = sat.ca.xes.PANEL["Ca"]
    if (z, m) != (20, 40):
        raise ValueError("expected 40Ca")
    shells = [
        replace(s, occupation=s.occupation - int(s.label == LABELS[h]))
        for s in kl.ke._parent(z, c)
    ]
    method = kl.ke.DiracFock(
        nuclear=kl.ke.NuclearModel.FERMI,
        nuclear_mass_number=m,
        basis_order=11,
        breit=False,
        qed=False,
        core_hole_stationary=True,
    )
    r = method.solve(
        z,
        shells,
        jj_configs=[kl.JJConfig(shells, 1.0)],
        ns=ns,
        use_physics_grid=False,
        r_max=75.0,
        tol=1e-9,
        orbital_tolerance=1e-8,
        max_iter=160,
    )
    diag = r.solver_diagnostics
    if not (
        r.converged
        and 0 <= r.residual <= 1e-9
        and diag["undamped_orbital_update_norm"] <= 1e-8
        and r.energy_components["max_same_kappa_overlap"] <= 1e-7
        and diag["_nuclear_profile"]["requested_mass_number"] == m
        and diag["_nuclear_profile"]["model"] == "fermi"
        and sum(s.occupation for s in shells) == 19
        and {s.label: s.occupation for s in r.subshells}
        == {s.label: s.occupation for s in shells}
    ):
        raise ArithmeticError(f"invalid vacancy {h}")
    return r


def extra_blocks(r, h, ledger, cache):
    """Fixed angular momenta reachable from the parent manifolds via allowed multipoles."""
    family, js = BLOCKS[h]
    core = [s for s in r.subshells if s.label != LABELS["N1"]]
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
    waves = {key: item[:2] for key, item in r.orbitals_by_subshell().items()}
    roots = {}
    for k, (ham, metric) in fields.items():
        _, states = mbpt._virtual_basis_from_fock(r, k, ham, metric, None, True)
        roots[str(k)] = [e for p, q, e in states[:3]]
        for n, (p, q, _e) in enumerate(states[:3], 3):
            waves[n, k] = p, q
    prefix = breit.breit_ci.configuration_string_of(core)
    groups = [["4s1" if h == "N1" else "4s2"]]
    for n in (3, 4, 5):
        add = (
            [f"{n}d1"]
            if h == "N1"
            else [f"4s1 {n}d1", f"{n}d2"] + [f"{j}d1 {n}d1" for j in range(3, n)]
        )
        groups.append(add)
    csfs = {j: [] for j in js}
    sizes = {j: [] for j in js}
    for group in groups:
        for conf in group:
            for c in enumerate_jj_csfs(prefix + " " + conf):
                if c.total_J2 in csfs:
                    csfs[c.total_J2].append(c)
        for j, v in csfs.items():
            sizes[j].append(len(v))
    out = {}
    for j, v in csfs.items():
        ham = matrix.build_ci_matrix(
            v,
            waves,
            None,
            ws,
            r.Z,
            ws["ns"],
            nuclear_potential=r._nuclear_potential,
            convol_cache=cache,
        )
        matrix._reset_memo()
        if not np.max(abs(ham - ham.T)) < 1e-10:
            raise ArithmeticError("non-Hermitian CI")
        rel = (ham - np.eye(len(ham)) * ledger["DF"]) * EV
        if sizes[j][0] and abs(rel[0, 0]) > 1e-6:
            raise ArithmeticError(f"changed DF {h} {j} {rel[0, 0]}")
        labels = []
        for c in v:
            holes = [
                name
                for name, label in LABELS.items()
                if name != "N1"
                for s in c.subshells
                if s.label == label and s.occupation == 2 * abs(s.kappa) - 1
            ]
            if len(holes) != int(h != "N1"):
                raise ArithmeticError("ambiguous hole label")
            labels.append(holes[0] if holes else "N1")
        out[family + str(j)] = dict(
            waves=waves,
            signatures=[sat.angular.csf_signature(c) for c in v],
            sizes=sizes[j][1:],
            H=rel,
            labels=labels,
        )
    return out, roots


def build(ns, h):
    start = time.perf_counter()
    if h == "neutral" or h in kl.LABELS:
        r, row = sat.ca.state("Ca", ns, h, False)
        ref = sat.fixture("nist_next/ca")["cases"]["Ca"][str(ns)]["parent"][h]
        if row["spinor_sha256"] != ref["spinor_sha256"]:
            raise ArithmeticError("changed frozen spinors")
    else:
        r = vacancy(ns, h)
    cache = kl.se.ConvolCache(r._bsp_data)
    info = dict(
        spinor_sha256=breit.spinor_hash(r.orbitals_by_subshell()),
        grid_sha256=sat.grid_hash(r._bsp_data),
        residual=r.residual,
        update=r.solver_diagnostics["undamped_orbital_update_norm"],
        occupation={s.label: s.occupation for s in r.subshells},
    )
    blocks = {}
    try:
        if h == "neutral":
            info.update(sat.continuum(r, cache, ns))
            shells, stacks, _ = cp.virtual_basis(r, 3, cache)
            for key in ("L1", "M1", "M2", "M3"):
                _, pv, _, gamma, n = cp._holes(
                    list(shells).index(LABELS[key]),
                    list(shells.values()),
                    stacks,
                    cache,
                )
                info["holes"][key] = dict(
                    shift_eV=-pv * EV, width_eV=gamma * EV, channels=n
                )
            info["holes"]["N1"] = dict(shift_eV=0.0, width_eV=0.0, channels=0)
        else:
            if h in kl.LABELS and h != "L3":
                block = sat.active_space(r, h, cache, ref)
                info.update(block.pop("info"))
                block["sizes"] = info["sizes"]
                family, js = BLOCKS[h]
                blocks[family + str(js[0])] = block
            else:
                info["ledger_Ha"] = ref["absolute_Ha"] if h == "L3" else post(r)
                blocks, info["roots_Ha"] = extra_blocks(r, h, info["ledger_Ha"], cache)
                if h == "L3":
                    v = blocks["L3"]
                    for size, b in zip(v["sizes"], ref["ci"]["blocks"], strict=True):
                        e, x = np.linalg.eigh(v["H"][:size, :size])
                        if (
                            max(
                                np.max(abs(e - b["levels_eV"])),
                                np.max(abs(x[0] ** 2 - b["strength"])),
                            )
                            > 1e-8
                        ):
                            raise ArithmeticError("changed L3 block")
    finally:
        cache.release_shared_banks()
    info.update(
        seconds=time.perf_counter() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    for b in blocks.values():
        b["origin"] = h
    return dict(info=info, blocks=blocks, ws=r._bsp_data if h == "K" else None)


def levels(s, depth):
    zero = sum(s["K"]["info"]["ledger_Ha"].values()) * EV
    holes = s["neutral"]["info"]["holes"]
    offsets = {}
    for h in LABELS:
        row = s[h]["info"]["ledger_Ha"]
        offsets[h] = (
            EV * sum(v for k, v in row.items() if k != "DF") + holes[h]["shift_eV"]
        )
    result = {}
    for state in s.values():
        for key, block in state["blocks"].items():
            n = block["sizes"][depth - 1]
            labels = block["labels"][:n]
            ham = block["H"][:n, :n] + np.diag([offsets[a] for a in labels])
            e, v = np.linalg.eigh(ham)
            v *= np.sign(v[np.argmax(abs(v), axis=0), np.arange(n)])
            if not np.max(abs(ham @ v - v * e)) < 1e-8:
                raise ArithmeticError("CI residual")
            width = np.array([holes[a]["width_eV"] for a in labels])
            e += state["info"]["ledger_Ha"]["DF"] * EV - zero
            result[key] = (e, v, v.T @ (width[:, None] * v))
    return result


# T=2s, L=2p, S=3s, M=3p, V=4s or nd. For p-to-p fine transitions
# the two j partners differ, allowing M1 and E2, within the same family.
KINDS = {"K": -1, "T": -1, "S": -1, "L": (1, -2), "M": (1, -2), "V": (-1, 2, -3)}
DEST = {"K": "TLSMV", "T": "LSMV", "L": "LSMV", "S": "MV", "M": "MV"}
UPPER = ("K1", "T1", "T3", "L1", "L3", "L5", "S1", "S3", "M1", "M3", "M5")


def allowed(upper, lower):
    from atomx.properties.transitions.angular import selection_rules

    a, b = upper[0], lower[0]
    if b not in DEST[a]:
        return []
    ji, jf = int(upper[1:]), int(lower[1:])
    modes = []
    for rank in range(1, 5):
        if not abs(ji - jf) <= 2 * rank <= ji + jf:
            continue
        for mode in ("E", "M"):
            if any(
                selection_rules(d, h, rank, mode)
                for d in np.atleast_1d(KINDS[b])
                for h in np.atleast_1d(KINDS[a])
                if a != b or d != h
            ):
                modes.append(mode + str(rank))
    return modes


def radial(mode, pairs, upper, lower, ws, lo, hi):
    """Batched signed-frequency Babushkin and magnetic operators on all pairs."""
    from atomx.constants import C
    from atomx.numerics.radial_workspace import eval_orbital_pair
    from atomx.numerics.special import scaled_spherical_jn
    from atomx.properties.transitions.multipole import radial_eL, radial_mL

    rank = int(mode[1])
    degree = 16
    cheb = np.polynomial.chebyshev
    nodes = cheb.chebpts1(degree + 1)
    energies = (hi + lo) / 2 + (hi - lo) * nodes / 2
    r = ws["gr"].ravel()
    weights = r**rank * ws["grw"].ravel()
    k = energies[:, None] / (EV * C)
    electric = mode[0] == "E"
    if electric:
        k = -k
    kernel = scaled_spherical_jn(rank, k * r) * weights
    if electric:
        cross = k * r * scaled_spherical_jn(rank + 1, k * r) * weights / (2 * rank + 3)
    p_f, q_f = (
        np.array([eval_orbital_pair(*lower[a], ws)[x].ravel() for a, b in pairs])
        for x in (0, 1)
    )
    p_i, q_i = (
        np.array([eval_orbital_pair(*upper[b], ws)[x].ravel() for a, b in pairs])
        for x in (0, 1)
    )
    plus = p_i * q_f + q_i * p_f
    if electric:
        diff = np.array([b[1] - a[1] for a, b in pairs])[:, None]
        table = (
            kernel @ (p_f * p_i + q_f * q_i).T
            + cross @ (diff * plus / (rank + 1) + p_i * q_f - q_i * p_f).T
        )
    else:
        table = kernel @ plus.T
    poly = cheb.chebfit(nodes, table, degree)
    error = 0.0
    for x in (-1.0, 0.0, 1.0):
        approx = cheb.chebval(x, poly)
        omega = ((hi + lo) + (hi - lo) * x) / (2 * EV)
        for j, (a, b) in enumerate(pairs):
            args = (*upper[b], *lower[a], ws, rank)
            direct = (
                radial_eL(*args, kappa_i=b[1], kappa_f=a[1], omega=-omega)
                if electric
                else radial_mL(*args, omega=omega)
            )
            error = max(error, abs(direct - approx[j]) / max(1.0, abs(direct)))
    if not error < 1e-8:
        raise ArithmeticError(f"radial interpolation {mode} {error}")
    return poly, error


def transition(a, b, channel, indices, systems, ws):
    from functools import cache

    from atomx.methods.dirac_fock import _orbital_overlap
    from atomx.properties.transitions import kl_lifetime as lt
    from atomx.properties.transitions.rates import einstein_A_prefactor

    modes = allowed(a, b)
    if not modes:
        return {}, {}
    upper, lower = channel[a], channel[b]

    @cache
    def overlap(f, i):
        if upper["origin"] == lower["origin"]:
            return float(i == f)
        return _orbital_overlap(*lower["waves"][f], *upper["waves"][i], ws)

    coeff = lt.multipoles(indices[b], indices[a], modes, overlap)
    energy = {n: y[a][0][None, :] - y[b][0][:, None] for n, y in systems.items()}
    grids = [x[x > 0] for x in energy.values() if np.any(x > 0)]
    if not grids:
        return {}, {}
    lo = min(np.min(e) for e in grids)
    hi = max(np.max(e) for e in grids)
    if hi - lo > 160:
        raise ArithmeticError(f"radial interval {a} {b}")
    if hi == lo:
        hi += 1.0
    data, checks = {}, {}
    for mode, co in coeff.items():
        if not co:
            continue
        rank = int(mode[1])
        poly, err = radial(mode, list(co), upper["waves"], lower["waves"], ws, lo, hi)
        checks[mode] = err
        d = np.einsum("tk,kfi->tfi", poly, np.asarray(list(co.values())), optimize=True)
        for n, y in systems.items():
            vf, vi = y[b][1], y[a][1]
            e = energy[n]
            t = 2 * (np.clip(e, lo, hi) - lo) / (hi - lo) - 1
            amp = np.polynomial.chebyshev.chebval(
                t, vf.T @ d[:, : len(vf), : len(vi)] @ vi, tensor=False
            )
            width = EV * AU_TIME_S * einstein_A_prefactor(1.0, rank) / (int(a[1:]) + 1)
            data[n, mode] = (
                amp * np.sqrt(width) * (np.maximum(e, 0) / EV) ** (rank + 0.5)
            )
    return data, checks


def branches(s, depths):
    from atomx.properties.transitions import kl_lifetime as lt

    ws = s["K"]["ws"]
    grid = sat.grid_hash(ws)
    if any(v["info"]["grid_sha256"] != grid for v in s.values()):
        raise ValueError("radial basis drift")
    c = {k: v for d in s.values() for k, v in d["blocks"].items()}
    systems = {n: levels(s, n) for n in depths}
    idx = {k: lt.expand(v["signatures"]) for k, v in c.items()}
    rates = {n: {} for n in depths}
    checks = []
    for a in UPPER:
        for b in c:
            mats, err = transition(a, b, c, idx, systems, ws)
            checks.extend(err.values())
            for (depth, mode), d in mats.items():
                rates[depth][a, b, mode] = d
    return systems, rates, max(checks)


def widths(level, rates, variant):
    """Avoid any use of the previous Kα correction within the radiative sum."""
    if variant not in {
        "full",
        "partial",
        "diagonal_radiation",
        "dipole",
        "no_M_donor",
        "no_lower",
        "no_M_width",
    }:
        raise ValueError("unknown lifetime control")
    rad = {k: np.zeros_like(v[2]) for k, v in level.items()}
    active = {}
    for key, d in rates.items():
        upper, lower, mode = key
        if variant == "partial" and not (
            upper == "K1" and lower.startswith("L") and mode == "E1"
        ):
            continue
        if variant == "dipole" and mode != "E1":
            continue
        if variant == "no_M_donor" and lower[0] in "MS" and upper[0] in "KTL":
            continue
        if variant == "no_lower" and upper != "K1":
            continue
        if variant == "no_M_width" and upper[0] in "MS":
            continue
        rad[upper] += d.T @ d
        if upper == "K1":
            active[lower, mode] = d
    if variant in ("partial", "diagonal_radiation"):
        rad = {k: np.diag(np.diag(v)) for k, v in rad.items()}
    total = {k: r + level[k][2] for k, r in rad.items()}
    if variant == "no_M_width":
        for k, g in total.items():
            if k[0] in "MS":
                g.fill(0.0)
    return active, rad, total


def shell_report(level, rates, rad, gamma):
    from atomx.properties.transitions import kl_lifetime as lt

    report = {}
    for a in UPPER:
        e, v, auger = level[a]
        row = dict(
            level_eV=e.tolist(),
            radiative_eV=np.diag(rad[a]).tolist(),
            auger_eV=np.diag(auger).tolist(),
            total_eV=np.diag(gamma[a]).tolist(),
            max_rad_offdiag_eV=np.max(abs(rad[a] - np.diag(np.diag(rad[a])))),
        )
        if a in ("K1", "T1", "L1", "L3", "S1", "M1", "M3"):
            x = lt.integrated_population(e, gamma[a], np.diag(v[0] ** 2))
            probability = {}
            for (src, b, mode), d in rates.items():
                if src == a:
                    probability[b + "_" + mode] = np.trace(d @ x @ d.T).real
            yield_rad = sum(probability.values())
            loss = np.trace(auger @ x).real
            if not (0 <= yield_rad <= 1 and abs(loss + yield_rad - 1) < 1e-8):
                raise ArithmeticError("branch loss imbalance")
            row.update(
                probability=probability,
                fluorescence=yield_rad,
                auger=loss,
                lifetime_fs=np.trace(x).real * EV * AU_TIME_S * 1e15,
            )
        report[a] = row
    return report


def halfmax(parts, peak):
    from scipy.optimize import brentq

    from atomx.properties.transitions.kl_satellites import density

    z, r = (np.concatenate([p[j].ravel() for p in parts]) for j in (0, 1))
    half = density(peak, z, r) / 2
    reach = []
    for step in (-0.025, 0.025):
        for k in range(1, 101):
            end = peak + k * step
            if density(end, z, r) < half:
                reach.append(
                    brentq(lambda x: float(density(x, z, r) - half), end - step, end)
                )
                break
    return reach[1] - reach[0] if len(reach) == 2 else None


def spectrum(level, rates, variant, beta, save=False):
    from scipy.linalg import solve_sylvester

    from atomx.properties.transitions import kl_lifetime as lt
    from atomx.properties.transitions.kl_satellites import density

    active, rad, total = widths(level, rates, variant)
    u, v, auger = level["K1"]
    x = lt.integrated_population(u, total["K1"], np.diag(v[0] ** 2))
    a = lt.decay(u, total["K1"])
    curves = []
    widths_eV = {}
    area = {}
    errors = []
    for (b, mode), d in active.items():
        lower = lt.decay(level[b][0], total[b])
        z, r = lt.poles(a, lower, x, d)
        curves.append((z, r))
        area[b + "_" + mode] = r.sum().real
        if mode == "E1" and b in ("L1", "L3", "M1", "M3"):
            f, i = np.unravel_index(np.argmax(r.real), r.shape)
            widths_eV[b] = dict(
                fwhm=-2 * z[f, i].imag,
                energy_eV=z[f, i].real,
                real_residue=r[f, i].real,
                imag_residue=r[f, i].imag,
            )
            center = z[f, i].real
            direct = solve_sylvester(
                a - 1j * center * np.eye(len(u)), lower.T.conj(), x @ d.T
            )
            value = np.trace(d @ direct).real / np.pi
            errors.append(abs(density(center, z, r) / value - 1))
    loss = np.trace(auger @ x).real
    if not abs(sum(area.values()) + loss - 1) < 1e-8 or not max(errors) < 1e-8:
        raise ArithmeticError("area or matrix response failed")
    summary, _ = sat.response(curves, sat.windows_from_reference())
    summary["yield_integral"] = summary.pop("area_s")
    if variant in ("full", "no_M_width", "no_lower", "dipole", "diagonal_radiation"):
        km, _ = sat.response(curves, (beta - 8, beta, beta + 8))
        summary["beta_eV"] = max(km["peaks"], key=lambda p: p["height"])["energy_eV"]
    summary.update(
        auger=loss,
        areas=area,
        principal=widths_eV,
        sylvester_relative=max(errors),
        lifetime_fs=np.trace(x).real * AU_TIME_S * EV * 1e15,
    )
    if save:
        summary["shells"] = shell_report(level, rates, rad, total)
        summary["local_fwhm_eV"] = {
            k: halfmax(curves, e) for k, e in summary["predicted_peaks_eV"].items()
        }
        z, r = (np.concatenate([p[j].ravel() for p in curves]) for j in (0, 1))
        y = density(np.arange(35000, 41001) / 10, z, r)
        if not (np.isfinite(y).all() and min(y) >= 0):
            raise ArithmeticError("nonpositive full spectrum")
        summary["spectrum"] = dict(
            start_eV=3500.0, step_eV=0.1, density_per_eV=y.tolist()
        )
        terms = dict()
        for key, d in rates.items():
            n, b, m = key
            terms["-".join(key)] = dict(
                shape=list(d.shape),
                nonzero=int(np.count_nonzero(d)),
                sum_squared_eV=np.sum(d * d),
                sha256=hashlib.sha256(
                    np.ascontiguousarray(d, dtype="<f8").tobytes()
                ).hexdigest(),
            )
        summary["rate_matrices"] = terms
    return summary


def compute(ns, s):
    start = time.perf_counter()
    systems, matrices, error = branches(s, (2, 3))
    coeff_s = time.perf_counter() - start
    parent = previous()["cases"][str(ns)]["spaces"]["3"]["partial_lifetime"]
    beta = EV * (
        sum(s["K"]["info"]["ledger_Ha"].values())
        - sum(sum(s[k]["info"]["ledger_Ha"].values()) for k in ("M2", "M3")) / 2
    )
    partial = spectrum(systems[3], matrices[3], "partial", beta)
    diff = max(
        abs(e - parent["curve"]["predicted_peaks_eV"][k])
        for k, e in partial["predicted_peaks_eV"].items()
    )
    if not (
        diff < 1e-6 and abs(partial["yield_integral"] - parent["yield_integral"]) < 1e-9
    ):
        raise ArithmeticError("previous partial lifetime drift")
    controls = dict(partial=partial)
    for tag in (
        "full",
        "no_lower",
        "diagonal_radiation",
        "dipole",
        "no_M_width",
        "no_M_donor",
    ):
        controls[tag] = spectrum(
            systems[3], matrices[3], tag, beta, save=tag == "full" and ns == 200
        )
    controls["two_d"] = spectrum(systems[2], matrices[2], "full", beta)
    return dict(
        states={k: r["info"] for k, r in s.items()},
        spectra=controls,
        beta_center_eV=beta,
        sizes={k: len(e) for k, (e, v, g) in systems[3].items()},
        radial_error=error,
        prior_replay_eV=diff,
        branches=len(matrices[3]),
        transition_s=coeff_s,
        total_s=time.perf_counter() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def observations():
    return dict(
        fluor=dict(
            value=0.164,
            uncertainty=0.004,
            sample="metallic Ca, 55Fe source, Si(Li)",
            source="https://www.sciencedirect.com/science/article/abs/pii/016890029391276S",
            locator="abstract",
        ),
        cf=dict(
            source="https://doi.org/10.1103/PhysRevA.94.042506",
            locator="Table II, CaF2, five symmetric fit, CF (eV)",
            KL2=[0.957, 0.009],
            KL3=[1.023, 0.006],
        ),
        km=dict(
            url="https://physics.nist.gov/cgi-bin/XrayTrans/search.pl?element=Ca&trans=All&units=eV",
            direct_eV=4012.76,
            uncertainty_eV=0.38,
            blend="KM2,3",
            ref="1d",
            theory_eV=[4014.32, 4014.68],
        ),
    )


def score(cases):
    prior = previous()["validation"]
    direct = {k: v["direct_eV"] for k, v in prior["nist"]["lines"].items()}
    main = cases["200"]["spectra"]["full"]
    scores = {k: prior["scores"][k] for k in ("previous", "NIST", "200_3_signed")}
    scores.update(
        {
            k: sat.line_score(r["predicted_peaks_eV"], direct)
            for k, r in cases["200"]["spectra"].items()
        }
    )
    shifts = {
        k: {
            line: main["predicted_peaks_eV"][line] - v["energy_eV"][line]
            for line in direct
        }
        for k, v in scores.items()
        if v["resolved"]
    }
    shifts["160"] = {
        line: main["predicted_peaks_eV"][line]
        - cases["160"]["spectra"]["full"]["predicted_peaks_eV"][line]
        for line in direct
    }
    numerical = all(abs(v) < 0.01 for k in ("160", "two_d") for v in shifts[k].values())
    lines = all(
        abs(scores["full"]["errors_eV"][k]) < abs(scores[base]["errors_eV"][k])
        for k in ("KL2", "KL3", "splitting")
        for base in ("previous", "NIST")
    )
    obs = observations()
    width_delta = {
        key: main["principal"][group]["fwhm"] - obs["cf"][key][0]
        for group, key in (("L1", "KL2"), ("L3", "KL3"))
    }
    yield_delta = main["yield_integral"] - obs["fluor"]["value"]
    return dict(
        scores=scores,
        shifts_eV=shifts,
        numerical=numerical,
        beats_both=lines,
        lifetime_stable=all(abs(v) < 0.01 for v in shifts["partial"].values()),
        widths_minus_cf_eV=width_delta,
        fluorescence_error=yield_delta,
        km_blend_error_eV=main["beta_eV"] - obs["km"]["direct_eV"],
        widths_pass=all(abs(v) <= obs["cf"][key][1] for key, v in width_delta.items()),
        yield_pass=bool(abs(yield_delta) <= obs["fluor"]["uncertainty"]),
    )


def sources():
    from atomx.numerics import radial_workspace, special
    from atomx.properties.transitions import kl_lifetime

    paths = [Path(__file__).resolve(), Path(sat.__file__).with_suffix(".json")]
    paths.extend(
        Path(m.__file__).resolve() for m in (cp, kl_lifetime, special, radial_workspace)
    )
    return sat.sources() | {
        str(p.relative_to(sat.ca.xes.ROOT)): sat.ca.xes.digest(p) for p in paths
    }


def run():
    start = time.perf_counter()
    initial = sources()
    load = os.getloadavg()[0]
    if any(
        os.environ.get(k) != "1"
        for k in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMBA_NUM_THREADS",
        )
    ):
        raise ValueError("use one BLAS, OMP and Numba thread")
    with ProcessPoolExecutor(4) as pool:
        work = {
            (n, h): pool.submit(build, n, h)
            for n in (200, 160)
            for h in ("M3", "L3", "M1", "N1", "M2", "L1", "K", "L2", "neutral")
        }
        states = {
            n: {h: work[n, h].result() for h in (*LABELS, "neutral")}
            for n in (200, 160)
        }
    solvers = time.perf_counter() - start
    with ProcessPoolExecutor(2) as pool:
        tasks = {str(n): pool.submit(compute, n, s) for n, s in states.items()}
        cases = {n: t.result() for n, t in tasks.items()}
    report = score(cases)
    if initial != sources():
        raise RuntimeError("source changed")
    worker = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    parent = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    timing = dict(
        elapsed_s=time.perf_counter() - start,
        worker_pool_s=solvers,
        total_cpu_s=sum(os.times()[:4]),
        rss_upper_MiB=(4 * worker + parent) / 1024,
        peak_child_KiB=worker,
        peak_parent_KiB=parent,
        load1=[load, os.getloadavg()[0]],
        affinity=sorted(os.sched_getaffinity(0)),
    )
    return dict(
        cases=cases,
        sources=initial,
        timing=timing,
        report=report,
        observations=observations(),
        kl_reference=previous()["validation"]["nist"],
        HARTREE_EV=EV,
        AU_TIME_S=AU_TIME_S,
    )


def _scalar(x):
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)


if __name__ == "__main__":
    result = run()
    print(result["timing"])
    print(result["report"]["scores"]["full"])
    (HERE / "ca.json").write_text(
        json.dumps(result, allow_nan=False, indent=1, default=_scalar) + "\n"
    )
