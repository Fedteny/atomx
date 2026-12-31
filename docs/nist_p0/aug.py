"""Energy-normalized Ne KLL partial self-energy. See aug.md for the protocol."""

import argparse
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from atomx.angular.recoupling import l_of_kappa
from atomx.config.jj_coupling import JJConfig
from atomx.constants import HARTREE_EV
from atomx.methods.dirac_fock import DiracFock
from atomx.numerics.bspline.evaluate import eval_P, eval_Q
from atomx.numerics.shooting.dirac_continuum import solve_dirac_continuum_many
from atomx.numerics.yk import compute_yk
from atomx.potentials.nuclear import make_nuclear_potential
from atomx.properties.transitions import k_emission as ke
from atomx.properties.transitions.auger_dispersion import (
    kll_angular,
    retarded_self_energy,
)
from atomx.types import NuclearModel
from docs.nist_spin.breit import spinor_hash
from docs.non_xas import xes

ELEMENTS = ("Ne", "Mg", "Ar")
K = (1, -1)
L = ((2, -1), (2, 1), (2, -2))
PAIRS = tuple(combinations_with_replacement(L, 2))
LABELS = {(s.n, s.kappa): s.label for s in ke._parent(10, xes.PANEL["Ne"][2])}


def label(pair):
    return "+".join(LABELS[k] for k in pair)


def solve(name, ns, holes):
    Z, MASS, CONFIG = xes.PANEL[name]
    shells = [
        replace(s, occupation=s.occupation - holes.count((s.n, s.kappa)))
        for s in ke._parent(Z, CONFIG)
    ]
    shells = [s for s in shells if s.occupation]
    result = DiracFock(
        nuclear=NuclearModel.FERMI,
        nuclear_mass_number=MASS,
        basis_order=11,
        breit=False,
        qed=False,
    ).solve(
        Z,
        shells,
        jj_configs=[JJConfig(shells, 1.0)],
        ns=ns,
        use_physics_grid=False,
        r_max=75.0,
        tol=1e-9,
        orbital_tolerance=1e-8,
        max_iter=160,
    )
    diag = result.solver_diagnostics
    update = diag["undamped_orbital_update_norm"]
    occ = {s.label: s.occupation for s in result.subshells}
    if not (
        result.converged
        and 0 <= result.residual <= 1e-9
        and 0 <= update <= 1e-8
        and result._bsp_data["ns"] == ns
        and occ == {s.label: s.occupation for s in shells}
        and diag["_nuclear_profile"]["requested_mass_number"] == MASS
    ):
        raise ValueError(f"unconverged state {holes}: {result.residual}, {update}")
    return result, dict(
        occupation=occ,
        energy_Ha=result.total_energy,
        spinor_sha256=spinor_hash(result.orbitals_by_subshell()),
        orbital_Ha=result.orbital_energies,
        residual=result.residual,
        update=update,
        iterations=result.iterations,
    )


def bound(name, ns):
    neutral, g = solve(name, ns, ())
    eps = g["orbital_Ha"]
    thresholds = dict(
        frozen=dict(
            ionization=-eps[LABELS[K]],
            doubles={label(p): -sum(eps[LABELS[k]] for k in p) for p in PAIRS},
        )
    )
    report = dict(ns=ns, ground=g, thresholds_Ha=thresholds)
    initial = {"neutral": neutral}
    if name == "Ne":
        kh, core = solve(name, ns, (K,))
        end = {label(p): solve(name, ns, p)[1] for p in PAIRS}
        thresholds["relaxed"] = dict(
            ionization=core["energy_Ha"] - g["energy_Ha"],
            doubles={k: s["energy_Ha"] - g["energy_Ha"] for k, s in end.items()},
        )
        report.update(core=core, daughters=end)
        initial["hole"] = kh
    return initial, report


R_CUT = 24.0
EDGES = np.array([0.0, 1.0, 4.0, 16.0, 64.0, 128.0, 512.0, 2048.0])


def quadrature(order, *, extend=False):
    panels = np.append(EDGES, 8192.0) if extend else EDGES
    x, w = np.polynomial.legendre.leggauss(order)
    halves = np.diff(panels)[:, None] * 0.5
    return (panels[:-1, None] + (x + 1) * halves).ravel(), (halves * w).ravel()


def radial(neutral, step, ng):
    ws = neutral._bsp_data
    knots = np.unique(np.r_[ws["t"], ws["tp"], R_CUT])
    knots = knots[knots <= R_CUT]
    cells = np.concatenate(
        [
            np.linspace(a, b, int(np.ceil((b - a) / step)), endpoint=False)
            for a, b in zip(knots[:-1], knots[1:], strict=True)
        ]
        + [[R_CUT]]
    )
    x, w = np.polynomial.legendre.leggauss(ng)
    h = np.diff(cells)[:, None] * 0.5
    gr = cells[:-1, None] + (x + 1) * h
    weights = h * w

    def potential(density, rank):
        return compute_yk(
            density.reshape(gr.shape), gr, weights, *gr.shape, rank
        ).ravel()

    r = gr.ravel()
    waves = {
        k: np.array([eval_P(p, ws, r), eval_Q(q, ws, r)])
        for k, (p, q, _) in neutral.orbitals_by_subshell().items()
    }
    volume = {k: potential(np.sum(x * x, axis=0), 0) for k, x in waves.items()}
    vertex = {
        k: potential(np.sum(waves[K] * waves[k], axis=0), l_of_kappa(k[1])) for k in L
    }
    wt = np.tile(weights.ravel(), 2)
    residual = 0.0
    occupied = {}
    for kappa in (-1, 1, -2):
        vectors = np.stack([x.ravel() for k, x in waves.items() if k[1] == kappa])
        gram = (vectors * wt) @ vectors.T
        residual = max(residual, np.max(abs(gram - np.eye(len(gram)))))
        occupied[kappa] = vectors
    if not residual < 1e-7:
        raise ValueError(f"bound metric error {residual}")
    return r, wt, waves, volume, vertex, occupied, residual


def field(r, volume, pair, name):
    Z, MASS, _ = xes.PANEL[name]
    charge = len(pair)
    hartree = sum((2 * abs(k[1]) - pair.count(k)) * v for k, v in volume.items())
    if not abs(r[-1] * hartree[-1] - (Z - charge)) < 1e-7:
        raise ValueError("wrong residual charge")
    nuc = make_nuclear_potential(Z, "fermi", MASS)
    spline = CubicSpline(np.r_[0.0, r, R_CUT], np.r_[0.0, r * hartree, Z - charge])

    def potential(rr):
        inside = rr < R_CUT
        y = -charge / rr
        rad = rr[inside]
        y[inside] = spline(rad) / rad + np.array(
            [nuc(v if v > 1e-20 else 0.0) for v in rad]
        )
        return y

    return potential


def channel(grid, pair, energies, shoot, name, *, neutral_field=False):
    r, wt, waves, volume, vertex, occupied, _ = grid
    angular = kll_angular(pair[0][1], pair[1][1])
    # Effective sources seen by each continuum. Apply the occupied-space
    # projector before contracting, preserving the continuum normalization.
    source = np.stack([(waves[b] * vertex[a]).ravel() for a, b in (pair, pair[::-1])])
    removed = () if neutral_field else pair
    potential = field(r, volume, removed, name)
    out = {}
    for k, coeff in angular.items():
        projected = source.copy()
        if k in occupied:
            o = occupied[k]
            gram = (o * wt) @ o.T
            projected -= np.linalg.solve(gram, (o * wt) @ source.T).T @ o
            if np.max(abs((o * wt) @ projected.T)) > 1e-10:
                raise ValueError("Pauli projection failure")
        forms = np.vstack([projected, source]) * wt
        _, continuum = solve_dirac_continuum_many(
            [(k, e) for e in energies],
            potential,
            n_grid=shoot,
            r_max=32.0,
            Z_residual=float(len(removed)),
            workers=1,
            interp_grid=r,
        )
        amplitudes = np.array(
            [forms @ np.asarray(continuum[k, e]).ravel() for e in energies]
        )

        out[k] = tuple(
            2 * np.pi * np.sum((v @ coeff.T) ** 2, axis=1)
            for v in (amplitudes[:, :2], amplitudes[:, 2:])
        )
    return out


def dispersion(energy, w, gamma, shell, on_shell):
    shifts = {}
    for cutoff in (128.0, 512.0, 2048.0, 8192.0):
        if cutoff == 8192.0 and energy[-1] < 2048.0:
            break
        use = energy < cutoff
        sigma = (
            retarded_self_energy(
                energy[use],
                gamma[use],
                w[use],
                shell=shell,
                on_shell_width=on_shell,
                cutoff=cutoff,
            )
            * HARTREE_EV
        )
        shifts[str(int(cutoff))] = sigma.real
    return dict(
        width_eV=-2 * sigma.imag,
        hole_real_eV=sigma.real,
        hole_imag_eV=sigma.imag,
        electron_real_eV=-sigma.real,
        real_by_cutoff_eV=shifts,
    )


def aggregate(channels):
    parts = [v["sigma"] for v in channels.values()]
    cuts = {
        k: sum(p["real_by_cutoff_eV"][k] for p in parts)
        for k in parts[0]["real_by_cutoff_eV"]
    }
    return dict(
        real_by_cutoff_eV=cuts,
        **{
            k: sum(p[k] for p in parts)
            for k in ("width_eV", "hole_real_eV", "hole_imag_eV", "electron_real_eV")
        },
    )


def evaluate(
    name, state, levels, *, dense=False, order=24, keep=False, neutral_field=False
):
    energy, w = quadrature(order, extend=name == "Ar")
    step, ng, shoot = (0.1, 20, 4000) if dense else (0.2, 16, 2000)
    grid = radial(state, step, ng)
    channels = {key: {} for key in levels}
    spectra = {}
    for pair in PAIRS:
        key = label(pair)
        ke = {k: t["ionization"] - t["doubles"][key] for k, t in levels.items()}
        continuum = channel(
            grid,
            pair,
            np.r_[energy, list(ke.values())],
            shoot,
            name,
            neutral_field=neutral_field,
        )
        gamma, raw = np.sum(list(continuum.values()), axis=0)
        if keep:
            spectra[key] = (gamma[: len(w)] * HARTREE_EV).tolist()
        for j, (method, energy0) in enumerate(ke.items(), start=len(w)):
            sigma = dispersion(energy, w, gamma[: len(w)], energy0, gamma[j])
            item = dict(kinetic_eV=energy0 * HARTREE_EV, sigma=sigma)
            if keep:
                item.update(
                    unprojected=dispersion(energy, w, raw[: len(w)], energy0, raw[j]),
                    by_kappa={
                        str(k): dispersion(energy, w, g[: len(w)], energy0, g[j])
                        for k, (g, _) in continuum.items()
                    },
                )
            channels[method][key] = item
    models = {}
    for k, v in channels.items():
        total = aggregate(v)
        if keep:
            total["unprojected"] = aggregate(
                {ch: dict(sigma=a["unprojected"]) for ch, a in v.items()}
            )
        models[k] = dict(channels=v, total=total)
    return dict(
        models=models,
        gamma_eV=spectra,
        gram_error=grid[-1],
        r_points=len(grid[0]),
        order=order,
        shoot=shoot,
        step=step,
        ng=ng,
    )


def series(name, ns):
    initial, data = bound(name, ns)
    for field_name, state in initial.items():
        levels = data["thresholds_Ha"]
        if field_name == "hole":
            levels = {"relaxed": levels["relaxed"]}
        item = dict(main=evaluate(name, state, levels, keep=(ns == 120)))
        if ns == 120:
            item.update(
                energy_check=evaluate(name, state, levels, order=12),
                radial_check=evaluate(name, state, levels, dense=True),
            )
        data[field_name] = item
    if ns == 120 and name == "Ne":
        data["neutral_hartree_control"] = {
            str(n): evaluate(
                name,
                initial["neutral"],
                {"frozen": data["thresholds_Ha"]["frozen"]},
                order=n,
                neutral_field=True,
            )
            for n in (12, 24)
        }
    return data


EXPERIMENT = xes.HERE / "xfel.json"
EXPERIMENT_SHA = "e2d2d9151bbe684bd4061119bc551e680841efd64f1c264d32eac4b4ea0fc35e"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def extract(model):
    if set(model["channels"]) != {label(pair) for pair in PAIRS}:
        raise ValueError("incomplete KLL set")
    parts = [model["total"]] + [
        model["channels"][label(pair)]["sigma"] for pair in PAIRS
    ]
    a = np.array([[item[k] for k in ("width_eV", "hole_real_eV")] for item in parts])
    if not np.isfinite(a).all() or np.any(a[:, 0] < 0):
        raise ValueError("invalid width or shift")
    np.testing.assert_allclose(a[0], a[1:].sum(axis=0), rtol=0, atol=1e-12)
    return a


def checks(case, orbitals, key):
    baseline = case["120"][orbitals]
    primary = baseline["main"]["models"][key]
    a = extract(primary)
    rows = [primary["total"]] + [v["sigma"] for v in primary["channels"].values()]

    def tail(item):
        cuts = sorted((int(k), v) for k, v in item["real_by_cutoff_eV"].items())
        return abs(cuts[-1][1] - cuts[-2][1])

    changes = {"tail": max(map(tail, rows))}
    for group, trial in (
        ("energy", baseline["energy_check"]),
        ("radial", baseline["radial_check"]),
        ("basis", case["160"][orbitals]["main"]),
    ):
        changes[group] = np.max(abs(a - extract(trial["models"][key])))
    return dict(
        max_change_eV=changes, numerical_pass=bool(max(changes.values()) < 1e-3)
    )


def assess(cases):
    if digest(EXPERIMENT) != EXPERIMENT_SHA:
        raise ValueError("changed Ne benchmark")
    anchors = json.loads(EXPERIMENT.read_bytes())["experimental_anchors"]
    width = anchors["observables"]["auger_eV"]
    threshold = anchors["observables"]["neutral_K_eV"]
    scores = {}
    for name in ELEMENTS:
        runs = cases[name]
        for orbitals, zero in [("neutral", "frozen")] + (
            [("neutral", "relaxed"), ("hole", "relaxed")] if name == "Ne" else []
        ):
            data = runs["120"]
            total = data[orbitals]["main"]["models"][zero]["total"]
            ionization = data["thresholds_Ha"][zero]["ionization"] * HARTREE_EV
            result = dict(
                **checks(runs, orbitals, zero),
                threshold_eV=ionization,
                width_eV=total["width_eV"],
                hole_real_eV=total["hole_real_eV"],
                hole_imag_eV=total["hole_imag_eV"],
                electron_real_eV=total["electron_real_eV"],
            )
            if name == "Ne":
                ew = total["width_eV"] - width["experiment"]
                et = ionization - threshold["experiment"]
                result.update(
                    width_error_eV=ew,
                    threshold_error_eV=et,
                    width_pass=bool(abs(ew) <= width["uncertainty"]),
                    threshold_pass=bool(abs(et) <= threshold["uncertainty"]),
                )
            scores[f"{name}_{orbitals}_{zero}"] = result
    return scores, dict(doi=anchors["doi"], auger_eV=width, threshold_eV=threshold)


def report(cases):
    scores, refs = assess(cases)
    files = [
        Path(__file__).resolve(),
        EXPERIMENT,
        Path(xes.__file__).resolve(),
        xes.ROOT / "docs/nist_spin/breit.py",
    ]
    files += [
        xes.ROOT / "src/atomx" / p
        for p in (
            "properties/transitions/auger_dispersion.py",
            "properties/transitions/k_emission.py",
            "angular/csf_hamiltonian.py",
            "angular/coefficients.py",
            "numerics/bspline/evaluate.py",
            "numerics/yk.py",
            "numerics/shooting/dirac_continuum.py",
            "numerics/shooting/dirac_sampling.py",
            "potentials/nuclear.py",
            "methods/dirac_fock.py",
            "constants.py",
        )
    ]
    meshes = {}
    for name in ("Ne", "Ar"):
        energy, weights = quadrature(24, extend=name == "Ar")
        meshes[str(8192 if name == "Ar" else 2048)] = dict(
            energy_Ha=energy.tolist(), weights_Ha=weights.tolist()
        )
    return dict(
        sources={str(p.relative_to(xes.ROOT)): digest(p) for p in files},
        HARTREE_EV=HARTREE_EV,
        convention="Retarded vacancy self-energy (Ha for kinetic grid, eV for widths and shifts). Opposite real sign on the electron leg.",
        continuum="Dirac, frozen daughter Hartree, Fermi nucleus, asymptote +2, delta-energy normalized, occupied projection on vertices",
        references=refs,
        meshes=meshes,
        summary=scores,
        cases=cases,
    )


def run(workers):
    tasks = [(name, ns) for name in ELEMENTS for ns in (120, 160)]
    if workers == 1:
        results = {pair: series(*pair) for pair in tasks}
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("spawn")
        ) as executor:
            jobs = {pair: executor.submit(series, *pair) for pair in tasks}
            results = {key: f.result() for key, f in jobs.items()}
    cases = {name: {str(n): results[name, n] for n in (120, 160)} for name in ELEMENTS}
    return report(cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    print(json.dumps(run(args.workers), indent=2, allow_nan=False))
