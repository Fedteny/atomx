"""Static-exchange KLL continuum panel. Protocol and limitations in aug.md."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from atomx.angular.recoupling import l_of_kappa
from atomx.constants import HARTREE_EV
from atomx.numerics.bspline.basis import prepare_bspline_data
from atomx.numerics.bspline.convol import ConvolCache
from atomx.numerics.bspline.dirac_assembly import build_dirac_matrices
from atomx.numerics.bspline.evaluate import eval_P, eval_Q
from atomx.numerics.bspline.integrals import SampledNuclearPotential
from atomx.numerics.yk import compute_yk
from atomx.properties.transitions.auger_dispersion import kll_angular
from atomx.properties.transitions.auger_exchange import (
    exchange_block,
    matched_continuum,
)
from docs.nist_p0 import aug as previous
from docs.non_xas import xes

HERE = Path(__file__).resolve().parent
P0 = HERE.parent / "nist_p0"
KAPPAS = (-1, 1, -2, 2, -3)
TREATMENTS = ("raw", "opw", "projected", "exchange")


def mesh(radius, step):
    ks = 11
    near = np.geomspace(2e-5, 0.1, 52)
    interior = np.linspace(0.1, radius - 0.3, 1 + int(np.ceil((radius - 0.4) / step)))
    r = np.r_[near, interior[1:], np.linspace(radius - 0.3, radius, 61)[1:]]
    t = np.r_[np.zeros(ks), r, np.full(ks - 1, radius)]
    return prepare_bspline_data(t, len(t) - ks, ks, n_gauss=16, kinetic_balance=True)


def dual(ws, wave):
    """Integrate both components against B splines at the cell Gauss nodes."""
    parts = []
    for k, v in zip(("p", "q"), wave, strict=True):
        b = ws["bsp_" + k]
        contrib = np.einsum("ij,ijk->ik", v * ws["grw"], b)
        cols = np.arange(b.shape[0])[:, None] + np.arange(b.shape[-1])
        parts.append(
            np.bincount(cols.ravel(), weights=contrib.ravel(), minlength=ws["ns"])
        )
    return np.concatenate(parts)


def representation(result, ws, *, vertices=True):
    """Embed native DF orbitals by metric projection, retaining the surface."""
    r, w = ws["gr"], ws["grw"]
    n = ws["ns"]
    h, s = build_dirac_matrices(n, -1, 0, ws)
    del h
    keep = np.r_[1 : n - 1, n + 1 : 2 * n]
    raw = result.orbitals_by_subshell()
    waves = {
        k: np.array([eval_P(p, result._bsp_data, r), eval_Q(q, result._bsp_data, r)])
        for k, (p, q, _) in raw.items()
    }
    duals = np.column_stack([dual(ws, v) for v in waves.values()])
    occupied = np.zeros_like(duals)
    occupied[keep] = solve(s[np.ix_(keep, keep)], duals[keep], assume_a="pos")

    def potential(a, b, rank):
        return compute_yk(np.sum(waves[a] * waves[b], axis=0), r, w, *r.shape, rank)

    error = 0.0
    surface = 0.0
    orbitals = {}
    for i, k in enumerate(waves):
        v = occupied[:, i]
        orbital = np.array([eval_P(v[:n], ws), eval_Q(v[n:], ws)])
        error = max(error, np.sqrt(np.sum(w * (orbital - waves[k]) ** 2)))
        surface = max(surface, abs(v[n - 2]), abs(v[-1]))
        orbitals[k] = v
    gram = 0.0
    for kap in set(k[1] for k in waves):
        group = np.array([v for k, v in orbitals.items() if k[1] == kap])
        gram = max(gram, np.max(abs(group @ s @ group.T - np.eye(len(group)))))
    if not (gram < 1e-7 and surface < 1e-4 and error < 1e-7):
        raise ValueError(f"unresolved bound transformation {gram=} {surface=} {error=}")
    direct = {k: potential(k, k, 0) for k in waves}
    sources = {}
    if vertices:
        vertex = {a: potential(a, previous.K, l_of_kappa(a[1])) for a in previous.L}
        sources = {
            pair: np.column_stack(
                [dual(ws, waves[b] * vertex[a]) for a, b in (pair, pair[::-1])]
            )
            for pair in previous.PAIRS
        }
    nuclear = np.array([result._nuclear_potential(x) for x in r.ravel()]).reshape(
        r.shape
    )
    return (
        orbitals,
        direct,
        nuclear,
        sources,
        dict(gram=gram, surface=surface, projection_L2=error),
    )


def radial_block(
    ws, cache, representation, kap, removed, e, *, full=True, daughter=None
):
    """Return continuum spinors in each prescribed spherical field."""
    orbitals, direct, nuclear, _, _ = representation if daughter is None else daughter
    n, r = ws["ns"], ws["gr"]
    occ = {a: 2 * abs(a[1]) - removed.count(a) for a in orbitals}
    local = nuclear + sum(occ[a] * direct[a] for a in orbitals)
    if not abs(local[-1, -1] * r[-1, -1] + len(removed)) < 1e-7:
        raise ValueError("Coulomb charge mismatch")
    h, s = build_dirac_matrices(n, kap, 0, ws, SampledNuclearPotential(r, local))
    empty = np.empty((2 * n, 0))
    # The daughter-field diagnostic deliberately keeps the projector
    # of the initial state. Only the frozen scattering field changes.
    occ_cols = [v for k, v in representation[0].items() if k[1] == kap]
    occupied = np.column_stack(occ_cols) if occ_cols else empty
    out = {}
    diagnostics = {}

    def run(key, columns):
        block = matched_continuum(ws, h, s, kap, len(removed), e, columns)
        diagnostics[key] = dict(
            residual=block.max_residual,
            overlap=block.max_overlap,
            matching=block.max_matching_error,
        )
        out[key] = block.coefficients

    if full:
        run("raw", empty)
        if occ_cols:
            run("projected", occupied)
            gram = occupied.T @ s
            out["opw"] = out["raw"] - occupied @ solve(
                gram @ occupied, gram @ out["raw"], assume_a="pos"
            )
        else:
            out["opw"] = out["projected"] = out["raw"]
    for a, v in orbitals.items():
        if occ[a]:
            h -= occ[a] * exchange_block(ws, cache, kap, a[1], v[:n], v[n:])
    if n > 1000:
        # The dense Mg grid exceeds 2 GiB if all multipole banks and the
        # generalized eigensolver workspace coexist. H is already complete.
        cache.release_shared_banks()
    run("exchange", occupied)
    return out, diagnostics


SCENARIOS = {
    "Mg_ground": ("Mg", "neutral", "frozen", 2),
    "Ne_K": ("Ne", "hole", "relaxed", 2),
    "Ne_daughter": ("Ne", "hole", "relaxed", 2),
    "Ne_ground": ("Ne", "neutral", "frozen", 2),
    "Ne_VN": ("Ne", "neutral", "frozen", 0),
}
INPUTS = {
    "aug.json": "3551c13df873d6e9bc8a0db8030087d268885e2ed72eaf0d34bff8ea463e1f9e",
    "complete.json": "09fee0483a2e5a42e19c805797f806592cd17a3bc3f82c49cf80456285218719",
}


def read(filename):
    path = P0 / filename
    if previous.digest(path) != INPUTS[filename]:
        raise ValueError("reference changed")
    return json.loads(path.read_bytes())


def inputs(case):
    name, orbitals, zero, _ = SCENARIOS[case]
    original = read("aug.json")["cases"][name]["120"]
    neutral, ground = previous.solve(name, 120, ())
    state = neutral
    fields = {}
    data = {"ground": ground}
    if orbitals == "hole":
        state, core = previous.solve(name, 120, (previous.K,))
        daughters = {}
        for pair in previous.PAIRS:
            ion, snapshot = previous.solve(name, 120, pair)
            daughters[previous.label(pair)] = snapshot
            if case == "Ne_daughter":
                fields[pair] = ion
        data.update(core=core, daughters=daughters)
        levels = dict(
            ionization=core["energy_Ha"] - ground["energy_Ha"],
            doubles={
                k: v["energy_Ha"] - ground["energy_Ha"] for k, v in daughters.items()
            },
        )
    else:
        eps = ground["orbital_Ha"]
        levels = dict(
            ionization=-eps[previous.LABELS[previous.K]],
            doubles={
                previous.label(p): -sum(eps[previous.LABELS[k]] for k in p)
                for p in previous.PAIRS
            },
        )
    if (
        any(original[k] != v for k, v in data.items())
        or levels != original["thresholds_Ha"][zero]
    ):
        raise ValueError("bound states changed")
    data["thresholds_Ha"] = levels
    ConvolCache(state._bsp_data).release_shared_banks()
    return state, levels, data, fields


def wave_groups(charge):
    groups = {}
    for pair in previous.PAIRS:
        for k, c in kll_angular(pair[0][1], pair[1][1]).items():
            groups.setdefault((k, pair if charge else ()), []).append((pair, c))
    return groups


def assemble(spectra, energy, weights, ke, indices, *, keep=False):
    channels = {}
    for j, (key, spec) in enumerate(spectra.items()):
        gamma = sum(spec.values())
        sigma = previous.dispersion(energy, weights, gamma[indices], ke[key], gamma[j])
        row = dict(kinetic_eV=ke[key] * HARTREE_EV, sigma=sigma)
        if keep:
            row["gamma_eV"] = (gamma[indices] * HARTREE_EV).tolist()
            row["partial"] = {
                str(k): previous.dispersion(energy, weights, g[indices], ke[key], g[j])
                for k, g in spec.items()
            }
        channels[key] = row
    return dict(channels=channels, total=previous.aggregate(channels))


def evaluate(state, levels, case, dense, fields):
    name, _, _, charge = SCENARIOS[case]
    radius = (24.0 if dense else 20.0) if name == "Mg" else (14.0 if dense else 12.0)
    step = 0.021 if dense else 0.028
    ws = mesh(radius, step)
    cache = ConvolCache(ws)
    rep = representation(state, ws)
    daughters = {
        p: representation(ion, ws, vertices=False) for p, ion in fields.items()
    }
    n = ws["ns"]
    keyset = [previous.label(p) for p in previous.PAIRS]
    ke = {k: levels["ionization"] - levels["doubles"][k] for k in keyset}
    e, w = previous.quadrature(24)
    f, v = previous.quadrature(12)
    energies = np.r_[list(ke.values()), e, f]
    treatments = ["exchange"] if dense else TREATMENTS
    spectra = {k: {key: {} for key in keyset} for k in treatments}
    diagnostics = []
    for (kap, removed), group in wave_groups(charge).items():
        solutions, diag = radial_block(
            ws,
            cache,
            rep,
            kap,
            removed,
            energies,
            full=not dense,
            daughter=daughters[removed] if case == "Ne_daughter" else None,
        )
        diagnostics.extend(diag.values())
        for pair, coefficients in group:
            key = previous.label(pair)
            sources = rep[3][pair].T
            for model, waves in solutions.items():
                amplitude = coefficients @ (sources @ waves)
                spectra[model][key][kap] = 2 * np.pi * np.sum(amplitude**2, axis=0)
    cache.release_shared_banks()
    checks = {k: max(d[k] for d in diagnostics) for k in diagnostics[0]}
    out = dict(
        ns=n,
        radius=radius,
        max_step=step,
        checks=checks,
        **rep[-1],
        factorizations=len(diagnostics),
        models={},
        field_checks={previous.label(p): v[-1] for p, v in daughters.items()},
    )
    for key, spec in spectra.items():
        out["models"][key] = assemble(
            spec, e, w, ke, slice(len(ke), len(ke) + len(e)), keep=not dense
        )
    out["lower_order"] = assemble(spectra["exchange"], f, v, ke, slice(-len(f), None))
    return out


def run_case(case):
    state, levels, data, fields = inputs(case)
    main = evaluate(state, levels, case, False, fields)
    dense = evaluate(state, levels, case, True, fields)
    return dict(bound=data, primary=main, radial=dense)


def free_limit():
    ws = mesh(12.0, 0.028)
    n = ws["ns"]
    e = np.array([0.002, 0.2, 30.0, 128.0, 512.0, 1900.0, 2048.0])
    rows = {}
    for k in KAPPAS:
        h, s = build_dirac_matrices(n, k, 0, ws)
        block = matched_continuum(ws, h, s, k, 0, e, np.empty((2 * n, 0)))
        phase = np.arcsin(np.sin(block.phase))
        if not np.max(abs(phase)) < 1e-5:
            raise ValueError("free scattering phase")
        rows[str(k)] = dict(
            phase_mod_pi=phase.tolist(),
            residual=block.max_residual,
            matching=block.max_matching_error,
        )
    return dict(energy_Ha=e.tolist(), by_kappa=rows)


def audit(case, data, archive):
    name, orbitals, zero, _ = SCENARIOS[case]
    original = archive["cases"][name]["120"]
    base = data["primary"]["models"]
    if set(base) != set(TREATMENTS):
        raise ValueError("missing continuum control")
    for grid in ("primary", "radial"):
        d = data[grid]
        if not (
            d["checks"]["matching"] < 1e-8
            and d["checks"]["residual"] < 1e-6
            and d["checks"]["overlap"] < 1e-8
        ):
            raise ValueError("failed interior or boundary checks")
    exchange = base["exchange"]
    a = previous.extract(exchange)
    changes = {}
    for label, row in (
        ("radial", data["radial"]["models"]["exchange"]),
        ("order", data["primary"]["lower_order"]),
    ):
        changes[label] = np.max(abs(a - previous.extract(row)))
    rows = [exchange["total"]] + [v["sigma"] for v in exchange["channels"].values()]
    changes["tail"] = max(
        abs(r["real_by_cutoff_eV"]["2048"] - r["real_by_cutoff_eV"]["512"])
        for r in rows
    )
    # Independent adaptive shooting references, without or with OPW.
    controls = {}
    if case != "Ne_daughter":
        old = (
            original["neutral_hartree_control"]["24"]
            if case == "Ne_VN"
            else original[orbitals]["main"]
        )["models"][zero]
        controls["opw"] = np.max(
            abs(previous.extract(base["opw"]) - previous.extract(old))
        )
        if case != "Ne_VN":
            raw = dict(
                total=old["total"]["unprojected"],
                channels={
                    k: dict(sigma=v["unprojected"]) for k, v in old["channels"].items()
                },
            )
            controls["raw"] = np.max(
                abs(previous.extract(base["raw"]) - previous.extract(raw))
            )
    totals = {k: v["total"] for k, v in base.items()}
    return dict(
        max_changes_eV=changes,
        shooting_error_eV=controls,
        totals=totals,
        numerical_pass=bool(
            max(changes.values()) < 1e-3 and max(controls.values(), default=0) < 1e-4
        ),
    )


def report(cases):
    if set(cases) != set(SCENARIOS):
        raise ValueError("missing field")
    archive = read("aug.json")
    checks = {key: audit(key, data, archive) for key, data in cases.items()}
    reference = read("complete.json")["cases"]["Ne"]["unclipped"]["terms_Ha"]["K"]
    vn = checks["Ne_VN"]["totals"]["exchange"]
    difference = dict(
        electron_real_eV=vn["electron_real_eV"] - reference["open_pv"] * HARTREE_EV,
        width_eV=vn["width_eV"] - reference["width"] * HARTREE_EV,
    )
    numerical = (
        all(v["numerical_pass"] for v in checks.values())
        and max(map(abs, difference.values())) < 1e-3
    )
    primary = checks["Ne_K"]["totals"]["exchange"]
    field = checks["Ne_daughter"]["totals"]["exchange"]
    delta = {k: field[k] - primary[k] for k in ("width_eV", "hole_real_eV")}
    width = archive["references"]["auger_eV"]
    prior = archive["summary"]["Ne_hole_relaxed"]["width_eV"]
    error = primary["width_eV"] - width["experiment"]
    return dict(
        checks=checks,
        vn_minus_box_eV=difference,
        numerical_pass=bool(numerical),
        daughter_field_change_eV=delta,
        observable=archive["references"],
        primary_width_error_eV=error,
        within_experiment=bool(abs(error) <= width["uncertainty"]),
        smaller_error_than_previous=bool(abs(error) < abs(prior - width["experiment"])),
        smaller_error_than_xfel=bool(
            abs(error) < abs(width["model"] - width["experiment"])
        ),
    )


def sources():
    files = [Path(__file__).resolve(), P0 / "aug.py", *(P0 / p for p in INPUTS)]
    files += [
        xes.ROOT / "src/atomx" / path
        for path in (
            "numerics/bspline/basis.py",
            "numerics/bspline/dirac_assembly.py",
            "numerics/bspline/convol.py",
            "numerics/bspline/integrals.py",
            "numerics/bspline/evaluate.py",
            "numerics/yk.py",
            "numerics/shooting/dirac_coulomb.py",
            "angular/csf_hamiltonian.py",
            "angular/coefficients.py",
            "angular/recoupling.py",
            "potentials/nuclear.py",
            "properties/transitions/auger_exchange.py",
            "properties/transitions/auger_dispersion.py",
            "methods/dirac_fock.py",
            "constants.py",
        )
    ]
    return {str(p.relative_to(xes.ROOT)): previous.digest(p) for p in files}


def run(workers):
    before = sources()
    free = free_limit()
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        jobs = {case: pool.submit(run_case, case) for case in SCENARIOS}
        cases = {case: job.result() for case, job in jobs.items()}
    result = report(cases)
    if before != sources():
        raise ValueError("source drift")
    e, w = previous.quadrature(24)
    return dict(
        sources=before,
        models={k: list(v) for k, v in SCENARIOS.items()},
        grid=dict(energy_Ha=e.tolist(), weights_Ha=w.tolist()),
        free=free,
        summary=result,
        cases=cases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    print(json.dumps(run(args.workers), indent=2, allow_nan=False))
