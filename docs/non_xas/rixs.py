"""Isolated-resonance La N4,5 RIXS. See rixs.md for assumptions and replay."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.special import voigt_profile

from atomx.angular.clebsch import clebsch_gordan
from atomx.angular.coefficients import ckm
from atomx.angular.wigner import wigner_9j
from atomx.constants import HARTREE_CM1, HARTREE_EV
from atomx.methods import rpa
from atomx.methods.dirac_fock import DFSolver, Subshell
from atomx.numerics.bspline.dirac_assembly import build_dirac_matrices
from atomx.properties.transitions.multipole import radial_eL
from atomx.reference_data.spectra import describe
from scripts.experimental_spectra import records

INCIDENT = 101.8
FWHM = (0.047 + 0.064) / 2
GAMMA = (0.103, 0.169)
LIU = dict(d1_eV=18.96, splitting_eV=0.212, ratio=1.016)
NIST = np.array([143354.7, 145949.0]) * (HARTREE_EV / HARTREE_CM1)
# Table 1, 10.1038/s41598-026-74863-z. Only used *after* solving.
FILMS = {
    "lco": ("La2CuO4", 18.716, 0.007),
    "lcco": ("La1.84Ca0.16CuO4", 18.732, 0.008),
    "lsco": ("La1.84Sr0.16CuO4", 18.711, 0.008),
    "lbco": ("La1.84Ba0.16CuO4", 18.693, 0.010),
}
PREFIX = "zenodo-17701942-"
CSV_SHA = "05c09101c61a355e1f239767afd887f9d51df75513bebf481581bfe46a977223"


def tensor(kp, kh, j, m, mp):
    """Coefficient of a†_p a_h. Only single-particle projections are doubled."""
    jp, jh = 2 * abs(kp) - 1, 2 * abs(kh) - 1
    mh = mp - 2 * m
    if abs(mh) > jh:
        return 0.0
    return (-1) ** ((jh - mh) // 2) * clebsch_gordan(jp, mp, jh, -mh, 2 * j, 2 * m)


@lru_cache(maxsize=128)
def coupling(kp, kc, kh, j, q):
    """<p h^-1, J q| C^1_q |p c^-1, 1 0>, in the TDHF phase convention."""
    # 5p (h) fills 4d (c). The minus is the hole contraction.
    jp = 2 * abs(kp) - 1
    return -sum(
        tensor(kp, kc, 1, 0, mp)
        * tensor(kp, kh, j, q, mp)
        * ckm(kc, mp, kh, mp - 2 * q, 1, 2 * q)
        for mp in range(-jp, jp + 1, 2)
        if abs(mp) < 2 * abs(kc) and abs(mp - 2 * q) < 2 * abs(kh)
    )


def emission(intermediate, final, radial, j):
    """Coherent spectator contraction followed by the magnetic-state trace."""
    by_particle = defaultdict(list)
    for (p, c), a in intermediate.items():
        by_particle[p].append((c, a))
    amplitude = np.zeros(3, dtype=complex)
    for (p, h), b in final.items():
        for c, a in by_particle[p]:
            coeff = np.conj(b) * a * radial[h, c]
            for i, q in enumerate((-1, 0, 1)):
                amplitude[i] += coeff * coupling(p[1], c[1], h[1], j, q)
    return abs(amplitude) ** 2


def ls_weights(orb, metric, state, l, j):
    """Project the two large components of nf (nl)^-1 with their radial metric."""
    pairs = [(p, h) for p, h in state if p[1] in (3, -4)]
    particle = np.stack([orb[p][0] for p, h in pairs])
    hole = np.stack([orb[h][0] for p, h in pairs])
    gram = (particle @ metric @ particle.T) * (hole @ metric @ hole.T)
    result = {}
    for L, S in [(1, 1), (2, 1), (1, 0)] if l == 2 else [(2, 1), (2, 0), (3, 1)]:
        if not abs(L - S) <= j <= L + S:
            continue
        projected = []
        for p, h in pairs:
            jp, jh = 2 * abs(p[1]) - 1, 2 * abs(h[1]) - 1
            # Coulomb phases in the TDHF kernel use Grant's reduced C.
            phase = (-1) ** ((jp + jh) // 2 + 1)
            scale = np.sqrt((jp + 1) * (jh + 1) * (2 * L + 1) * (2 * S + 1))
            coefficient = wigner_9j(6, 1, jp, 2 * l, 1, jh, 2 * L, 2 * S, 2 * j)
            projected.append(state[p, h] * phase * scale * coefficient)
        result[f"{2 * S + 1}{'SPDF'[L]}"] = np.vdot(projected, gram @ projected).real
    return result


def root(orb, data, eps, particles, l, j):
    """TDA uses the A block alone, retaining its signed off-diagonals."""
    holes = [(6 - l, l), (6 - l, -l - 1)]
    block = rpa.solve_rpa(orb, data, eps, holes, particles, 2 * j, (-1) ** (3 + l))
    w, x = np.linalg.eigh(block.A)
    ns = data["ns"]
    _, metric = build_dirac_matrices(ns, 3, 0, data)
    n = 2 if l == 2 else 1
    states = [dict(zip(block.ph_pairs, x[:, i], strict=True)) for i in range(n)]
    weights = [ls_weights(orb, metric[:ns, :ns], s, l, j) for s in states]
    i = int(np.argmax([a["3D"] for a in weights]))
    state = states[i]
    residual = np.max(abs(block.A @ x[:, :n] - w[:n] * x[:, :n]))
    f_weight = sum(abs(v) ** 2 for (p, _), v in state.items() if p[1] in (3, -4))
    if not (
        residual <= 1e-9
        and np.all(np.diff(w[: n + 1]) > 1e-9)
        and w[0] > 0
        and f_weight > 0.5
        and weights[i]["3D"] == max(weights[i].values())
    ):
        raise ValueError(f"unresolved or wrong TDA root {weights}")
    info = dict(
        dim=len(w),
        excitation_eV=w[i] * HARTREE_EV,
        root_index=i,
        f_large_component_LS=weights,
        residual_Ha=residual,
        f_weight=f_weight,
    )
    controls = {}
    if l == 2:
        dipole = [rpa.reduced_dipole(orb, data, p, c) for p, c in block.ph_pairs]
        absorption = abs(np.array(dipole) @ x[:, :2]) ** 2 / 3
        info["first_two_E1_strengths_M0_au"] = absorption.tolist()
        info["first_two_energies_eV"] = (w[:2] * HARTREE_EV).tolist()
        info["stronger_than_other_satellite"] = bool(absorption[i] > absorption[1 - i])
        if not absorption[i] > 0:
            raise ValueError("dark resonance")
        controls["lowest_pole"] = states[0]
        delta = INCIDENT - w * HARTREE_EV
        if min(abs(delta)) > 1:
            # Real, off-resonance resolvent. Both absorption and decay are signed.
            drive = np.asarray(dipole) / np.sqrt(3.0)
            projected = (x.T @ drive) / delta
            two = x[:, :2] @ projected[:2]
            full = x @ projected
            residual = INCIDENT * full - HARTREE_EV * (block.A @ full) - drive
            info["resolvent_residual"] = np.max(abs(residual))
            if not info["resolvent_residual"] < 1e-9:
                raise ValueError("failed zero-width resolvent")
            controls["two_pole_zero_width"] = dict(
                zip(block.ph_pairs, two, strict=True)
            )
            controls["full_zero_width"] = dict(zip(block.ph_pairs, full, strict=True))
    return state, info, controls


def doublet(orb, data, eps, particles):
    mid, pole, controls = root(orb, data, eps, particles, 2, 1)
    radial = {
        (h, c): radial_eL(*orb[h], *orb[c], data, L=1)
        for h in [(5, 1), (5, -2)]
        for c in [(4, 2), (4, -3)]
    }
    branches = []
    checks = {name: [] for name in controls}
    for j, weights in [(1, [0.5, 0.0, 0.5]), (2, [0.3, 0.4, 0.3])]:
        final, info, _ = root(orb, data, eps, particles, 1, j)
        for name, ket in controls.items():
            checks[name].append(emission(ket, final, radial, j).sum())
        strengths = emission(mid, final, radial, j)
        if not (
            strengths.sum() > 0
            and np.allclose(strengths / strengths.sum(), weights, atol=1e-12, rtol=0)
        ):
            raise ValueError("invalid E1 magnetic weights")
        branches.append(dict(info, E1_q_strengths_au=strengths.tolist()))
    losses = np.array([b["excitation_eV"] for b in branches])
    if not losses[0] < losses[1] < INCIDENT:
        raise ValueError("invalid doublet ordering")
    rates = (
        np.array([b["E1_q_strengths_au"] for b in branches])
        * (INCIDENT - losses[:, None]) ** 3
    )
    # k_out orthogonal to the quantization axis accepts q=0 and half of q=±1.
    side = rates[:, 1] + rates[:, ::2].sum(axis=1) / 2
    return dict(
        angular_ratio_min=side[0] / side[1],
        control_ratios={
            name: (a / b) * ((INCIDENT - losses[0]) / (INCIDENT - losses[1])) ** 3
            for name, (a, b) in checks.items()
        },
        d1_eV=losses[0],
        splitting_eV=losses[1] - losses[0],
        ratio=rates[0].sum() / rates[1].sum(),
        ratio_perpendicular=rates[0, ::2].sum() / rates[1, ::2].sum(),
        NIST_errors_eV=(losses - NIST).tolist(),
        intermediate=pole,
        final=branches,
    )


def calculate(ns):
    occupied = [[-1], [-1, 1, -2], [-1, 1, -2, 2, -3], [-1, 1, -2, 2, -3], [-1, 1, -2]]
    shells = [
        Subshell(n, k, 2 * abs(k)) for n, ks in enumerate(occupied, 1) for k in ks
    ]
    df = DFSolver(
        Z=57,
        subshells=shells,
        ns=ns,
        ks=9,
        r_max=50,
        nuclear="point",
        starting_potential="tfda",
    )
    result = df.solve(tol=1e-8, max_iter=100)
    if not result.converged or not result.residual <= 1e-8:
        raise ValueError("unconverged La3+ field")
    orb = {key: (p, q) for key, (p, q, _) in result.orbitals_by_subshell().items()}
    eps = {(s.n, s.kappa): result.orbital_energies[s.label] for s in shells}
    v, e = rpa.dense_continuum_virtuals(result, kappas=(1, -2, 3, -4), e_cap=200.0)
    orb.update(v)
    eps.update(e)
    # The synthetic radial index is ordered by energy within each kappa.
    f = [p for p in v if p[1] in (3, -4)]
    cases = dict(
        f100=[p for p in f if e[p] <= 100], pf100=[p for p in v if e[p] <= 100]
    )
    if ns == 100:
        cases.update(lowest_f=[p for p in f if p[0] == 100], f200=f, pf200=list(v))
    return dict(
        DF_residual=result.residual,
        DF_Ha=result.total_energy,
        **{
            name: doublet(orb, df.bsp_data, eps, parts) for name, parts in cases.items()
        },
    )


def films(rows):
    out = {}
    for meta, x, y in rows:
        tag = meta["id"].removeprefix(PREFIX)
        if tag not in FILMS or not meta["id"].startswith(PREFIX):
            continue
        expected = dict(
            element="La",
            technique="RIXS",
            material=FILMS[tag][0],
            edge="N4,5",
            axis="energy_loss",
            x_unit="eV",
            y_unit="counts",
            n=214,
            channel="linear horizontal",
            signal="raw_RIXS_int",
            sha256=CSV_SHA,
            locator=f"Fig_1_B.csv ({tag.upper()}_energy, {tag.upper()}_raw_RIXS_int)",
        )
        if (
            tag in out
            or any(meta[k] != v for k, v in expected.items())
            or meta["conditions"]["incident_energy_eV"] != INCIDENT
            or meta["conditions"]["grazing_angle_deg"] != 30
        ):
            raise ValueError("wrong RIXS scan")
        describe(meta, x, y)  # re-hash numeric arrays against each catalog fingerprint
        out[tag] = (meta, x, y)
    if out.keys() != FILMS.keys():
        raise ValueError("missing RIXS scans")
    return out


def profile(x, d1, split, ratio, fwhm):
    sigma = fwhm / np.sqrt(8 * np.log(2))
    return (
        ratio * voigt_profile(x - d1, sigma, GAMMA[0])
        + voigt_profile(x - (d1 + split), sigma, GAMMA[1])
    ) / (ratio + 1)


def score(x, y, d1, split, ratio, fwhm=FWHM):
    if not (
        split > 0
        and ratio > 0
        and fwhm > 0
        and np.ptp(y) > 0
        and np.all(y >= 0)
        and np.all(np.diff(x) > 0)
    ):
        raise ValueError("invalid doublet or raw counts")
    model = profile(x, d1, split, ratio, fwhm)
    mass = trapezoid(model, x)
    observed = y / trapezoid(y, x)
    residual = model / mass - observed
    return dict(
        r=np.corrcoef(y, model)[0, 1],
        R=(residual @ residual) / (observed @ observed),
        window_fraction=mass,
        both_in_window=bool(x[0] <= d1 < d1 + split <= x[-1]),
    )


def compare(model, x, y, d1, sigma):
    e, split, ratio = (model[k] for k in ["d1_eV", "splitting_eV", "ratio"])
    result = dict(
        d1_error_eV=e - d1,
        within_table_uncertainty=bool(abs(e - d1) <= sigma),
        absolute=score(x, y, e, split, ratio),
        conditioned_on_table_d1=score(x, y, d1, split, ratio),
        fwhm_extremes={str(w): score(x, y, e, split, ratio, w) for w in (0.047, 0.064)},
    )
    if "ratio_perpendicular" in model:
        result["rejected_lowest_pole"] = score(
            x, y, e, split, model["control_ratios"]["lowest_pole"]
        )
        result["perpendicular"] = score(x, y, e, split, model["ratio_perpendicular"])
    return result


def convergence(main, checks):
    d1, split, ratio = [
        max(abs(m[k] - main[k]) for m in checks)
        for k in ("d1_eV", "splitting_eV", "ratio")
    ]
    dr = ratio / main["ratio"]
    return dict(
        max_d1_change_eV=d1,
        max_splitting_change_eV=split,
        max_ratio_relative_change=dr,
        passed=bool(max(d1, split) <= 0.010 and dr <= 0.01),
    )


def summarize(scans, case):
    if scans.keys() != FILMS.keys():
        raise ValueError("incomplete absolute comparison")
    tests = [sample["scores"][case] for sample in scans.values()]
    refs = [
        sample["scores"]["LaAlO3_transfer"]["absolute"] for sample in scans.values()
    ]
    absolute = [s["absolute"] for s in tests]
    gate = all(
        s["within_table_uncertainty"]
        and s["absolute"]["both_in_window"]
        and s["absolute"]["r"] > ref["r"]
        and s["absolute"]["R"] < ref["R"]
        for s, ref in zip(tests, refs, strict=True)
    )
    return dict(
        mae_d1_eV=np.mean([abs(s["d1_error_eV"]) for s in tests]),
        mean_r=np.mean([a["r"] for a in absolute]),
        mean_R=np.mean([a["R"] for a in absolute]),
        mean_conditioned_r=np.mean([s["conditioned_on_table_d1"]["r"] for s in tests]),
        absolute_gate=gate if case != "LaAlO3_transfer" else None,
    )


def report():
    low, high = calculate(80), calculate(100)
    models = {k: high[k] for k in ("lowest_f", "f100", "pf100")}
    models["LaAlO3_transfer"] = LIU
    scans = {}
    for tag, (meta, x, y) in films(records()).items():
        _, d1, sigma = FILMS[tag]
        scores = {k: compare(m, x, y, d1, sigma) for k, m in models.items()}
        scans[tag] = dict(
            source=meta, table_d1_eV=d1, table_uncertainty_eV=sigma, scores=scores
        )
    here = Path(__file__).resolve()
    return dict(
        baseline="57312b69",
        script_sha256=hashlib.sha256(here.read_bytes()).hexdigest(),
        model="free La3+ DC/VN TDA, 4d J=1 triplet D pole, 5p J=1,2 lowest losses, static E1",
        transfer_doi="10.1021/acs.jpcc.3c02011",
        LaAlO3_transfer=LIU,
        NIST_LaIV_eV=NIST.tolist(),
        HARTREE_EV=HARTREE_EV,
        HARTREE_CM1=HARTREE_CM1,
        gaussian_FWHM_eV=FWHM,
        lorentz_HWHM_eV=GAMMA,
        ns80=low,
        ns100=high,
        convergence={
            k: convergence(high[k], [low[k], high[k.replace("100", "200")]])
            for k in ("f100", "pf100")
        },
        scans=scans,
        summary={k: summarize(scans, k) for k in models},
        same_sample_independent_prediction=None,
        sota_claim=False,
    )


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, ensure_ascii=False, allow_nan=False))
