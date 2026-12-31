"""Finite-lifetime Ne XFEL threshold interventions and separate width anchors."""

import argparse
import json
import re
import resource
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from atomx.constants import AU_RATE_PER_S, BOHR_RADIUS_M, HARTREE_EV
from atomx.methods.dirac_fock import SCFResult
from atomx.scattering.models import ContinuumModel
from atomx.scattering.photoionization.subshell import subshell_photoionization
from atomx.xfel import (
    GaussianPulse,
    KineticGraph,
    add_fluorescence,
    build_atomic_rate_table,
)
from atomx.xfel.atomic_rates import _state_path
from atomx.xfel.cascade import _table_key

ROOT = Path(__file__).resolve().parents[2]
BASE = {(1, -1): 2, (2, -1): 2, (2, 1): 2, (2, -2): 4}
CM2 = (100 * BOHR_RADIUS_M) ** 2
MODEL = ContinuumModel.fac_frozen_core(n_grid=16000, r_max=80)
FLUENCES = (1, 3, 10, 30, 100, 300, 1000)
ARCHIVE = "17d9126593cda0a18a7e47f1d62833b125e57d5110e603eea351402765c008ae"
REFERENCE = "e296819e8a4950c3dc2bd8d7c1179b4166ea6347180c6859184343e8799d2d0c"
# Neutral, then Ne+ through Ne4+. XATOM E(eV) column of the 1s SCF orbital, negated.
KSHELL = [857.031821, 881.922691, 911.985164, 946.843662, 986.235256]
RAW = [
    "a856359db1d9cd99e63620ddac4e4057f79d96bdf7a4508671a64335580c6806",
    "9a01013a34b458d3b2b88e686ad32e1a7fc2e12f4d2de714cac0647348e9a27f",
    "dc8fcc91415d3e8f72cbca08693c1c8b4133a65e5e333abd3ff0e1aa188e04ed",
    "7e4f9a1dbe9d646a739d8d09d4341d96cf9ac54649ba5d383056a4c77d469f46",
    "61d02052e29b2b2a6de8e4158c445a2d7f59b4010de8312348ff11b1356014ed",
]


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def verified(path, expected):
    if digest(path) != expected:
        raise ValueError(f"changed input {path}")
    return json.loads(path.read_text())


def load_table(directory, rebuild):
    if rebuild:
        return build_atomic_rate_table(
            10, BASE, 1000, checkpoint_dir=directory / "checkpoints", workers=1
        )
    for q, (energy, fingerprint) in enumerate(zip(KSHELL, RAW, strict=True)):
        path = directory / (f"xatom_p{6 - q}/result.out" if q else "xatom_neutral.out")
        match = re.search(r"^#\s+1s\s+2\s+[-.\d]+\s+(-[.\d]+)", path.read_text(), re.M)
        if digest(path) != fingerprint or not match or -float(match[1]) != energy:
            raise ValueError(f"changed external threshold {path}")
    return verified(directory / "ne_1000eV.json", ARCHIVE)


def load_scf(config, directory, table):
    meta = table["provenance"]["scf"][_table_key(config)]
    path = _state_path(directory / "checkpoints", config).with_suffix(".h5")
    if (
        meta["identity"] != table["provenance"]["identity"]
        or not meta["converged"]
        or digest(path) != meta["h5_sha256"]
    ):
        raise ValueError("wrong SCF identity")
    scf = SCFResult.load(str(path))
    if not scf.converged or abs(scf.total_energy - meta["energy_hartree"]) > 1e-9:
        raise ValueError("wrong SCF state")
    return scf


def cross_sections(result, thresholds=None):
    pi = subshell_photoionization(
        result,
        [1000],
        continuum_model=MODEL,
        thresholds_eV=thresholds,
        orbitals=list(thresholds) if thresholds else None,
    )
    values = {}
    for s in result.subshells:
        if not s.occupation or s.label not in pi.sigma_by_orbital_a0_sq:
            continue
        sigma = float(pi.sigma_by_orbital_a0_sq[s.label][0]) * CM2
        if not np.isfinite(sigma) or (sigma > 0) != (
            pi.provenance["thresholds_eV"][s.label] < 1000
        ):
            raise ValueError("closed PI channel or invalid cross section")
        values[f"{s.n},{s.kappa}"] = sigma
    return values, pi.provenance["thresholds_eV"]


def interventions(table, loader):
    rows = table["configs"]
    mask_a, mask_b, orbital = {}, {}, {}
    diagnostics = []
    drift = []
    for key, row in rows.items():
        occ = row["occupations"]
        q = 10 - sum(occ.values())
        r = loader({tuple(map(int, k.split(","))): n for k, n in occ.items()})
        native, _ = cross_sections(r, row["thresholds_eV"])
        orbital[key], th = cross_sections(r)
        if (
            native.keys() != orbital[key].keys()
            or native.keys() != row["sigma_cm2"].keys()
        ):
            raise ValueError("changed orbital set")
        for shell, x in native.items():
            old = row["sigma_cm2"][shell]
            if (old == 0) != (x == 0):
                raise ValueError("changed native PI threshold")
            if old:
                drift.append(abs(x / old - 1))
        if q > 4 or occ.get("1,-1") != 2 or occ.get("2,-1") != 2:
            continue
        new, _ = cross_sections(r, {"1s1/2": KSHELL[q]})
        (mask_a if q == 4 else mask_b)[key] = new
        diagnostics.append(
            dict(
                key=key,
                charge=q,
                native_K_eV=row["thresholds_eV"]["1s1/2"],
                Gu_K_eV=th["1s1/2"],
                xatom_K_eV=KSHELL[q],
                native_K_cm2=native["1,-1"],
                matched_K_cm2=new["1,-1"],
            )
        )
    if len(mask_a) != 3 or len(mask_b) != 9 or len(orbital) != 134 or max(drift) > 1e-5:
        raise ValueError(
            f"invalid intervention count or native PI drift {len(mask_a)} {len(mask_b)} {len(orbital)} {max(drift)}"
        )
    return (
        dict(native={}, A=mask_a, B=mask_b, AB=mask_a | mask_b, Gu=orbital),
        diagnostics,
        max(drift),
    )


def width_anchors(table, loader):
    radiative = add_fluorescence(table, loader)
    khole = BASE.copy()
    khole[1, -1] = 1
    r = radiative["configs"][_table_key(khole)]
    a, g = (sum(e["rate"] for e in r[k]) for k in ("auger", "radiative"))
    hbar = HARTREE_EV / AU_RATE_PER_S
    # Mueller et al., ApJ 836 166, Tables 4 and 5, and quoted NIST threshold.
    values = {
        "total_eV": ((a + g) * hbar, 0.261, 0.005),
        "auger_eV": (a * hbar, 0.257, 0.006),
        "radiative_eV": (g * hbar, 0.0036, 0.0005),
        "yield": (g / (a + g), 0.0138, 0.0021),
        "neutral_K_eV": (
            table["configs"][_table_key(BASE)]["thresholds_eV"]["1s1/2"],
            870.23,
            0.18,
        ),
    }
    return dict(
        doi="10.3847/1538-4357/836/2/166",
        auger_per_s=a,
        radiative_per_s=g,
        observables={
            k: dict(model=x, experiment=y, uncertainty=s, within=abs(x - y) <= s)
            for k, (x, y, s) in values.items()
        },
    )


class Window(GaussianPulse):
    """Default XATOM Gaussian support, t=±4 FWHM (p_multiple=8)."""

    @property
    def support_fs(self):
        return (self.center_fs - 4 * self.fwhm_fs, self.center_fs + 4 * self.fwhm_fs)


def independent(table, states, fluence):
    """Rebuild the daughter graph from occupation changes. Time in FWHM units."""
    rows = table["configs"]
    index = {k: i for i, k in enumerate(states)}
    n = len(index)
    light, dark = np.zeros((2, n, n))
    for key, row in rows.items():
        initial = {
            tuple(map(int, k.split(","))): v for k, v in row["occupations"].items()
        }
        i = index[key]

        def insert(matrix, changes, value, config=initial, source=i):
            daughter = config.copy()
            for shell, change in changes:
                daughter[shell] = daughter.get(shell, 0) + change
            if min(daughter.values()) < 0:
                raise ValueError("invalid daughter")
            j = index[_table_key({k: v for k, v in daughter.items() if v})]
            matrix[j, source] += value
            matrix[source, source] -= value

        for shell, sigma in row["sigma_cm2"].items():
            insert(
                light, [(tuple(map(int, shell.split(","))), -1)], sigma * fluence / CM2
            )
        for ch in row["auger"]:
            insert(
                dark,
                [(tuple(ch[k]), v) for k, v in (("hole", 1), ("s1", -1), ("s2", -1))],
                ch["rate"] * 100e-15,
            )
    y = np.zeros(n)
    y[index[_table_key(BASE)]] = 1
    b = 4 * np.log(2)

    def jac(t, _):
        return dark + np.sqrt(b / np.pi) * np.exp(-b * t * t) * light

    result = solve_ivp(
        lambda t, x: jac(t, x) @ x,
        (-4, 4),
        y,
        method="BDF",
        jac=jac,
        atol=1e-14,
        rtol=1e-10,
        max_step=0.02,
    )
    if (
        not result.success
        or np.max(abs(result.y.sum(axis=0) - 1)) > 1e-8
        or result.y.min() < -1e-9
    ):
        raise ArithmeticError("independent solve failed")
    return result.y[:, -1]


def evolve(table, mask, width=0):
    # Carry only the operators used in the kinetic graph. No native threshold
    # metadata is attached to recomputed diagnostic cross sections.
    rows = {
        k: dict(
            occupations=r["occupations"],
            auger=r["auger"],
            sigma_cm2=r["sigma_cm2"] | mask.get(k, {}),
        )
        for k, r in table["configs"].items()
    }
    model = dict(
        Z=10,
        base_nelec=10,
        photon_energy_eV=1000,
        configs=rows,
        provenance={"continuum_bandwidth_fwhm_eV": width},
    )
    graph = KineticGraph.from_rate_table(model, BASE)
    if (
        len(graph.state_ids) != 135
        or sum(len(r["auger"]) for r in rows.values()) != 250
    ):
        raise ValueError("changed kinetics graph")
    initial = rows[_table_key(BASE)]
    sigma = sum(initial["sigma_cm2"].values())
    sweep = []
    for f in FLUENCES:
        pulse = Window(1000, f / CM2, 100, bandwidth_fwhm_eV=width)
        result = graph.solve(pulse, rtol=1e-9, atol=1e-13)
        pop = result.populations
        neutral_residual = abs(
            pop[-1, graph.indices[graph.initial_state]] - np.exp(-sigma * f / CM2)
        )
        charge_residual = np.max(abs(result.mean_charge - result.electrons_emitted))
        conservation = np.max(abs(pop.sum(axis=1) - 1))
        probs = np.bincount(result.charges, weights=pop[-1], minlength=11)
        if (
            neutral_residual > 1e-8
            or charge_residual > 1e-8
            or conservation > 1e-8
            or pop.min() < -1e-9
            or not np.isfinite(probs).all()
        ):
            raise ArithmeticError("probability, charge or analytic neutral gate")
        sweep.append(
            dict(
                fluence_au=f,
                population=probs.tolist(),
                mean_charge=result.mean_charge[-1],
                conservation=conservation,
                min_population=pop.min(),
                charge_residual=charge_residual,
                neutral_residual=neutral_residual,
            )
        )
    check = independent(model, result.state_ids, FLUENCES[-1])
    residual = float(np.max(abs(check - pop[-1])))
    if residual > 1e-7:
        raise ArithmeticError("BDF disagrees")
    return dict(sweep=sweep, independent_max_difference=residual)


def evaluate(models):
    raw = verified(ROOT / "tests/data/ne_xfel_charge_vs_fluence.json", REFERENCE)
    reference = {}
    for row in raw["rows"]:
        f = row["fluence_au"]
        if f not in FLUENCES:
            continue
        p = np.asarray(row["pop_end"])
        if f in reference or p.shape != (11,) or p.min() < 0 or abs(p.sum() - 1) > 5e-4:
            raise ValueError("invalid reference")
        np.testing.assert_allclose(
            p @ np.arange(11), row["mean_charge"], atol=1e-12, rtol=0
        )
        reference[f] = p / p.sum()
    if set(reference) != set(FLUENCES) or raw["photon_energy_eV"] != 1000:
        raise ValueError("unmatched reference")
    for model in models.values():
        sweep = model["sweep"]
        if tuple(r["fluence_au"] for r in sweep) != FLUENCES:
            raise ValueError("incomplete model")
        for r in sweep:
            p = reference[r["fluence_au"]]
            r["TV"] = float(0.5 * abs(r["population"] - p).sum())
            r["delta_q"] = r["mean_charge"] - p @ np.arange(11)
        model["mean_TV"] = float(np.mean([r["TV"] for r in sweep]))
        model["mae_q"] = float(np.mean([abs(r["delta_q"]) for r in sweep]))
    a, b, ab, n = (
        models[k]["sweep"][-1]["mean_charge"] for k in ("A", "B", "AB", "native")
    )
    gap = reference[1000] @ np.arange(11) - n
    return dict(
        xatom=[r for r in raw["rows"] if r["fluence_au"] in FLUENCES],
        change_A=a - n,
        change_B=b - n,
        interaction=ab - a - b + n,
        fraction_A=(a - n) / gap,
        half_gap=bool((a - n) / gap >= 0.5),
        improves_both=all(
            models["AB"][k] < models["native"][k] for k in ("mean_TV", "mae_q")
        ),
    )


def averaged_edges(result, row, width):
    """Integrate photon number density only over each edge's open interval."""
    from scipy.special import ndtr, roots_hermitenorm, roots_legendre

    sigma = width / np.sqrt(8 * np.log(2))
    coarse, fine = {}, {}
    crossings = []
    for sh in result.subshells:
        if not sh.occupation:
            continue
        key = f"{sh.n},{sh.kappa}"
        edge = row["thresholds_eV"][sh.label]
        lower = (edge - 1000) / sigma
        if lower >= 8:
            coarse[key] = fine[key] = 0.0
            continue

        def rule(level, cut=lower):
            if cut <= -8:
                x, w = roots_hermitenorm(4 * level)
                return x, w / np.sqrt(2 * np.pi)
            x, w = roots_legendre(16 * level)
            h = (8 - cut) / 2
            x = (x + 1) * h + cut
            return x, w * h * np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)

        x, w = rule(1)
        y, v = rule(2)
        if abs(v.sum() - ndtr(-lower)) > 1e-11:
            raise ArithmeticError("bandwidth integral lost photons")
        pi = subshell_photoionization(
            result,
            1000 + sigma * np.r_[x, y],
            continuum_model=MODEL,
            thresholds_eV={sh.label: edge},
            orbitals=[sh.label],
        )
        values = pi.sigma_by_orbital_a0_sq[sh.label] * CM2
        if not np.isfinite(values).all() or values.min() <= 0:
            raise ArithmeticError("unphysical open cross section")
        coarse[key] = float(w @ values[: len(x)])
        fine[key] = float(v @ values[len(x) :])
        if lower > -8:
            crossings.append(
                dict(
                    shell=key,
                    threshold_eV=edge,
                    above=float(ndtr(-lower)),
                    sigma_cm2=fine[key],
                )
            )
    return coarse, fine, crossings


def bandwidth(table, loader, width):
    coarse, fine, near = {}, {}, {}
    for key, row in table["configs"].items():
        r = loader(
            {tuple(map(int, k.split(","))): n for k, n in row["occupations"].items()}
        )
        coarse[key], fine[key], crossings = averaged_edges(r, row, width)
        if crossings:
            near[key] = crossings
    if sum(map(len, fine.values())) != 378:
        raise ValueError("incomplete PI coverage")
    sigma_max = max(
        abs(v - coarse[k][s]) for k, row in fine.items() for s, v in row.items()
    )
    lo = evolve(table, coarse, width)
    hi = evolve(table, fine, width)
    delta = max(
        np.max(abs(np.array(a["population"]) - b["population"]))
        for a, b in zip(lo["sweep"], hi["sweep"], strict=True)
    )
    return dict(
        fwhm_eV=width,
        near=near,
        high=hi,
        low=lo,
        max_change_cm2=sigma_max,
        max_change_probability=delta,
        converged=bool(sigma_max < 1e-24 and delta < 1e-4),
    )


def main(directory, rebuild):
    before = time.monotonic()
    table = load_table(directory, rebuild)

    def loader(config):
        return load_scf(config, directory, table)

    anchors = width_anchors(table, loader)
    masks, edges, drift = interventions(table, loader)
    print("PI complete", time.monotonic() - before, flush=True)
    models = {}
    for name, mask in masks.items():
        models[name] = evolve(table, mask)
        print(
            name,
            models[name]["sweep"][-1]["mean_charge"],
            time.monotonic() - before,
            flush=True,
        )
    score = evaluate(models)
    broad = []
    for width in (5, 10):
        result = bandwidth(table, loader, width)
        if result["converged"]:
            deltas = [
                a["mean_charge"] - b["mean_charge"]
                for a, b in zip(
                    result["high"]["sweep"], models["native"]["sweep"], strict=True
                )
            ]
            result.update(
                change_q=deltas,
                gate=bool(abs(deltas[0]) < 0.001 and deltas[-1] >= 0.25),
            )
        print(
            width,
            result["converged"],
            result["max_change_cm2"],
            result["max_change_probability"],
            time.monotonic() - before,
            flush=True,
        )
        broad.append(result)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    if peak > 3072:
        raise MemoryError("3 GiB exceeded")
    print("wall,peak_MiB", time.monotonic() - before, peak)
    return dict(
        Ne_1keV="monochromatic 100 fs FWHM, +/-400 fs, finite Auger, no shake or fluorescence",
        script_sha256=digest(__file__),
        reference_sha256=REFERENCE,
        archive_sha256=None if rebuild else ARCHIVE,
        source_identity=table["provenance"]["identity"],
        xatom_orbital_output_sha256=RAW,
        xatom_K_eV=KSHELL,
        native_PI_max_relative_drift=drift,
        matched_K=edges,
        models=models,
        score=score,
        experimental_anchors=anchors,
        bandwidth=broad,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    # The continuum batch defaults to os.cpu_count(), ignoring taskset on
    # Python 3.10. Limit the CLI run to a single worker, including radial solves.
    from unittest.mock import patch

    with patch("os.cpu_count", return_value=1):
        out = main(args.directory, args.rebuild)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(out["score"])
