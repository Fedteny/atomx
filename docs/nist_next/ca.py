"""Relaxed one-vacancy external doubles for Ca and its Mg and Ar controls."""

import argparse
import json
import multiprocessing as mp
import os
import resource
import time
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

from atomx.constants import HARTREE_EV as EV
from atomx.methods import mbpt
from docs.nist_p0 import compare, complete, kl
from docs.nist_spin import breit
from docs.non_xas import xes

NAMES = ("Ca", "Mg", "Ar")
VALENCE = {"Ca": "4s1/2", "Mg": "3s1/2"}
HOLES = tuple(kl.LABELS)
MAIN = "unclipped"
FIELDS = ("KL2", "KL3", "centroid", "splitting")
SHELL_D = (2, -3)
HERE = Path(__file__).resolve().parent


def pair_fraction(g_a, q_a, g_b, q_b, same_shell):
    """Probability that a specified antisymmetric magnetic pair is present."""
    if not (g_a >= 2 and g_b >= 2 and 0 <= q_a <= g_a and 0 <= q_b <= g_b):
        raise ValueError("invalid subshell occupancy")
    if same_shell:
        if (g_a, q_a) != (g_b, q_b):
            raise ValueError("inconsistent repeated shell")
        return q_a * (q_a - 1) / (g_a * (g_a - 1))
    return q_a * q_b / (g_a * g_b)


def fraction(a, b, vacancy):
    ga, gb = 2 * abs(a.kappa), 2 * abs(b.kappa)
    return pair_fraction(
        ga, ga - (vacancy == a.label), gb, gb - (vacancy == b.label), a.label == b.label
    )


def virt(result, lmax, cache):
    """Fock field of the actual spherical occupations, with no further hole."""
    kappas = [-1] + [k for l in range(1, lmax + 1) for k in (l, -l - 1)]
    fields = mbpt._build_closed_shell_focks(
        result, kappas, cache=cache, potential_mode="VN", factored_exchange=True
    )
    stacks = {}
    gram = 0.0
    occupied_max = max(result.orbital_energies.values())
    for k in kappas:
        h, s = fields.pop(k)
        occ, states = mbpt._virtual_basis_from_fock(
            result, k, h, s, np.finfo(float).max, True
        )
        if not states or states[0][2] <= occupied_max + 1e-10:
            raise ArithmeticError(f"occupied-virtual gap failed {k}/{occupied_max}")
        vec = np.column_stack([np.r_[p, q] for p, q, e in occ + states])
        gram = max(gram, float(np.max(abs(vec.T @ s @ vec - np.eye(vec.shape[1])))))
        p, q, e = zip(*states, strict=True)
        stacks[k] = np.column_stack(p), np.column_stack(q), np.asarray(e)
    if not gram < 1e-7:
        raise ArithmeticError("invalid Dirac metric")
    return stacks, gram


def energy_groups(table, valence):
    sums = {"all": sum(table.values())}
    if valence:
        sums["with_valence"] = sum(
            x for key, x in table.items() if valence in key.split("+")
        )
        sums["valence_pair"] = table[f"{valence}+{valence}"]
    return sums


def doubles(result, stacks, cache, name, hole):
    """Sum all external positive-branch pairs and a nested d-wave subset."""
    raw = result.orbitals_by_subshell()
    val = VALENCE.get(name)
    labels = list(result.subshells)
    occupied = {s.label: s.occupation for s in labels}
    if occupied != {
        s.label: 2 * abs(s.kappa) - int(s.label == kl.LABELS.get(hole)) for s in labels
    }:
        raise ValueError("wrong occupied shell counts")

    def energy(a, b, virtual):
        def bra(sh):
            p, q, n = raw[sh.n, sh.kappa]
            if n != sh.occupation:
                raise ValueError("wrong shell spinor")
            return p, q, result.orbital_energies[sh.label], sh.kappa

        return float(
            mbpt._mbpt2_pair_contribution(
                *bra(a),
                *bra(b),
                virtual,
                list(virtual),
                result._bsp_data,
                cache,
                multipole_max=None,
                same_ab=a.label == b.label,
            )
        )

    table = {}
    frozen = {key: {} for key in HOLES}
    for a, b in combinations_with_replacement(labels, 2):
        key = a.label + "+" + b.label
        factor = fraction(a, b, kl.LABELS.get(hole))
        e = energy(a, b, stacks) if factor else 0.0
        if not np.isfinite(e) or e > 0:
            raise ArithmeticError("nonphysical pair energy")
        table[key] = factor * e
        if hole == "neutral":
            for h, label in kl.LABELS.items():
                frozen[h][key] = fraction(a, b, label) * e
    row = dict(pairs_Ha=table, groups_Ha=energy_groups(table, val))
    if hole == "neutral":
        row["frozen_Ha"] = {k: energy_groups(f, val) for k, f in frozen.items()}
    if val:
        a = next(s for s in labels if s.label == val)
        dd = {k: stacks[k] for k in SHELL_D}
        low = {k: (p[:, :1], q[:, :1], eps[:1]) for k, (p, q, eps) in dd.items()}
        row["d_Ha"] = dict(
            pair=energy(a, a, dd),
            lowest_pair=energy(a, a, low),
            roots={str(k): float(e[0]) for k, (_, _, e) in low.items()},
            gap=min(e[0] for _, _, e in low.values()) - result.orbital_energies[val],
        )
    return row


def state(name, ns, hole, stripped):
    z, m, config = xes.PANEL[name]
    if hole == "neutral":
        if stripped:
            raise ValueError("no stripped neutral")
        r = kl.neutral(name, ns)
        row = dict(
            terms_Ha={"DF": r.total_energy},
            occupation={s.label: s.occupation for s in r.subshells},
            residual=r.residual,
            update=r.solver_diagnostics["undamped_orbital_update_norm"],
            max_same_kappa_overlap=r.energy_components["max_same_kappa_overlap"],
        )
    else:
        p = kl.ke._parent(z, config)
        if stripped:
            p = [s for s in p if s.label != VALENCE[name]]
        method = kl.ke.DiracFock(
            nuclear=kl.ke.NuclearModel.FERMI,
            nuclear_mass_number=m,
            basis_order=11,
            breit=True,
            qed=True,
            core_hole_stationary=True,
        )
        r, row = kl.ke._state(z, p, hole, method, ns)
    row.update(
        spinor_sha256=breit.spinor_hash(r.orbitals_by_subshell()),
        eps_Ha=r.orbital_energies,
    )
    return r, row


def calculate(task):
    name, ns, hole, stripped = task
    t = time.monotonic()
    r, row = state(*task)
    elapsed = time.monotonic() - t
    cache = kl.se.ConvolCache(r._bsp_data)
    if not stripped:
        stacks, gram = virt(r, 11, cache)
        row.update(
            gram=gram,
            counts={str(k): len(e) for k, (_, _, e) in stacks.items()},
            models={},
        )
        for key, (n, l) in complete.SPACES.items():
            if ns == n:
                subset = {k: v for k, v in stacks.items() if mbpt.l_of_kappa(k) <= l}
                row["models"][key] = doubles(r, subset, cache, name, hole)
    cache.release_shared_banks()
    if name == "Ca" and not stripped:
        from docs.nist_next import ca_edges

        row["absolute_Ha"] = ca_edges.absolute_terms(r, row["terms_Ha"]["DF"])
        if hole != "neutral":
            row["ci"] = ca_edges.active_ci(r, hole, row["terms_Ha"]["DF"], cache)
        cache.release_shared_banks()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(task, "DF", elapsed, "wall", time.monotonic() - t, "MiB", rss, flush=True)
    if rss > 2048:
        raise MemoryError("worker above 2 GiB")
    return row


def sources():
    from docs.nist_next import ca_edges

    files = (
        Path(__file__).resolve(),
        Path(compare.__file__),
        Path(complete.__file__),
        kl.HERE / "comparison.json",
        kl.HERE / "complete.json",
        kl.HERE / "kl.json",
        compare.old.HERE / "breit.json",
        breit.TABLE,
    )
    return (
        kl.sources()
        | ca_edges.sources()
        | {str(p.relative_to(xes.ROOT)): xes.digest(p) for p in files}
    )


def schedule():
    for ns in (200, 160):
        for n in NAMES:
            for key in ("neutral", *HOLES):
                yield n, ns, key, False
    for n in VALENCE:
        for ns in (200, 160):
            for key in HOLES:
                yield n, ns, key, True


def worker(task):
    try:
        return task, calculate(task), None
    except (
        ArithmeticError,
        RuntimeError,
        ValueError,
        AssertionError,
        MemoryError,
    ) as ex:
        print(task, repr(ex), flush=True)
        return task, None, repr(ex)


def run(workers):
    before = sources()
    t = time.monotonic()
    first = os.getloadavg()[0]
    out = {
        n: {str(ns): {"parent": {}, "stripped": {}} for ns in (200, 160)} for n in NAMES
    }
    failures = {}
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for (name, ns, hole, strip), row, err in pool.imap_unordered(
            worker, schedule()
        ):
            label = "stripped" if strip else "parent"
            if err:
                failures[f"{name}/{ns}/{label}/{hole}"] = err
            else:
                out[name][str(ns)][label][hole] = row
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    peak = (
        workers * usage.ru_maxrss + resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    ) / 1024
    timing = dict(
        workers=workers,
        wall_s=time.monotonic() - t,
        worker_cpu_s=usage.ru_utime + usage.ru_stime,
        worker_peak_MiB=usage.ru_maxrss / 1024,
        rss_bound_MiB=peak,
        load_1min=[first, os.getloadavg()[0]],
    )
    if peak > 8192:
        failures["memory"] = "8 GiB aggregate budget exceeded"
    if before != sources():
        failures["source"] = "changed source during run"
    return dict(
        sources=before,
        spaces={k: list(v) for k, v in complete.SPACES.items()},
        HARTREE_EV=EV,
        cases=out,
        failures=failures,
        timing=timing,
    )


def check_pairs(model, sh, valence, neutral):
    table = model["pairs_Ha"]

    def key(pair):
        a, b = pair.split("+")
        return tuple(sorted((a, b)))

    expected = set(combinations_with_replacement(sorted(s.label for s in sh), 2))
    if (
        len(table) != len(expected)
        or {key(k) for k in table} != expected
        or not all(np.isfinite(v) and v <= 0 for v in table.values())
        or model["groups_Ha"] != energy_groups(table, valence)
    ):
        raise ValueError("invalid occupied pair ledger")
    if valence:
        d = model["d_Ha"]
        if not (
            model["groups_Ha"]["valence_pair"] <= d["pair"] <= d["lowest_pair"] <= 0
            and d["gap"] > 0
            and set(d["roots"]) == {"2", "-3"}
        ):
            raise ValueError("invalid d-wave channel")
    if neutral:
        by_label = {s.label: s for s in sh}
        frozen = {}
        for hole, label in kl.LABELS.items():
            pairs = {
                k: e * fraction(*(by_label[x] for x in k.split("+")), label)
                for k, e in table.items()
            }
            frozen[hole] = energy_groups(pairs, valence)
        if frozen != model["frozen_Ha"]:
            raise ValueError("invalid frozen occupancies")


def validate(data, terms):
    if (
        data["sources"] != sources()
        or data["HARTREE_EV"] != EV
        or data["failures"]
        or data["spaces"] != {k: list(v) for k, v in complete.SPACES.items()}
        or set(data["cases"]) != set(NAMES)
    ):
        raise ValueError("incomplete run or changed physical inputs")
    anchor = compare.read(kl.HERE / "kl.json")["cases"]
    prior = compare.read(compare.old.HERE / "breit.json")["cases"]
    maxerr = 0.0
    for name, grids in data["cases"].items():
        z, m, c = xes.PANEL[name]
        sh = kl.ke._parent(z, c)
        if set(grids) != {"160", "200"}:
            raise ValueError("missing radial control")
        for n, models in grids.items():
            if set(models["parent"]) != {"neutral", *HOLES} or set(
                models["stripped"]
            ) != (set(HOLES) if name in VALENCE else set()):
                raise ValueError("missing states")
            for label, results in models.items():
                strip = label == "stripped"
                for hole, d in results.items():
                    occ = {
                        s.label: 2 * abs(s.kappa) - int(s.label == kl.LABELS.get(hole))
                        for s in sh
                        if not (strip and s.label == VALENCE[name])
                    }
                    if not (
                        occ == d["occupation"]
                        and set(d["eps_Ha"]) == set(occ)
                        and all(np.isfinite(v) and v < 0 for v in d["eps_Ha"].values())
                        and len(d["spinor_sha256"]) == 64
                        and 0 <= d["residual"] <= 1e-9
                        and 0 <= d["update"] <= 1e-8
                        and 0 <= d["max_same_kappa_overlap"] <= 1e-7
                    ):
                        raise ValueError("invalid state")
                    if hole == "neutral":
                        a = anchor[name][n]
                        if (
                            d["eps_Ha"] != a["eps_Ha"]
                            or d["terms_Ha"]["DF"] != a["energy_Ha"]
                            or d["spinor_sha256"] != a["spinor_sha256"]
                        ):
                            raise ValueError("neutral reference drift")
                    else:
                        old = prior[name]["160"]["states"][hole]
                        if (
                            d["nucleus"] != old["nucleus"]
                            or abs(d["energy_Ha"] - sum(d["terms_Ha"].values())) >= 1e-9
                        ):
                            raise ValueError("hole nuclear or energy ledger drift")
                        if (
                            n == "160"
                            and not strip
                            and (
                                breit.check_state(d, old) != 0
                                or d["spinor_sha256"] != old["spinor_sha256"]
                            )
                        ):
                            raise ValueError("hole reference drift")
                    if strip:
                        continue
                    keys = {k for k, v in complete.SPACES.items() if str(v[0]) == n}
                    if (
                        not d["gram"] < 1e-7
                        or d["counts"]
                        != terms[name][MAIN if n == "200" else "previous_ns"]["counts"]
                        or set(d["models"]) != keys
                    ):
                        raise ValueError("changed virtual space")
                    for key, row in d["models"].items():
                        check_pairs(row, sh, VALENCE.get(name), hole == "neutral")
                        if hole == "neutral":
                            for h, e in row["frozen_Ha"].items():
                                particle = terms[name][key]["terms_Ha"][h]["particle"]
                                err = abs(row["groups_Ha"]["all"] - e["all"] - particle)
                                if not err < 1e-9:
                                    raise ValueError("frozen pair limit failed")
                                maxerr = max(maxerr, err)
    return maxerr


def photon(energies):
    """Input state energies in eV, with positive cost to make a hole."""
    return compare.old.doublet(*(energies["K"] - energies[h] for h in ("L2", "L3")))


def reorganize(states, key):
    g = states["neutral"]["models"][key]
    holes = {}
    for hole in HOLES:
        r = states[hole]["models"][key]
        d = {
            name: (e - g["frozen_Ha"][hole][name]) * EV
            for name, e in r["groups_Ha"].items()
        }
        if "d_Ha" in g:
            for name in ("pair", "lowest_pair"):
                d["d_" + name] = (r["d_Ha"][name] - g["d_Ha"][name]) * EV
        holes[hole] = dict(
            frozen_cost=(g["frozen_Ha"][hole]["all"] - g["groups_Ha"]["all"]) * EV,
            relaxed_cost=(r["groups_Ha"]["all"] - g["groups_Ha"]["all"]) * EV,
            reorganization=d,
        )
    increments = {
        k: photon({hole: v["reorganization"][k] for hole, v in holes.items()})
        for k in holes["K"]["reorganization"]
    }
    return dict(holes_eV=holes, photon_delta_eV=increments)


def summarize(data):
    old = compare.run()
    if old != compare.read(kl.HERE / "comparison.json"):
        raise ValueError("changed baseline")
    terms = compare.read(kl.HERE / "complete.json")["cases"]
    maxerr = validate(data, terms)
    refs = compare.read(breit.TABLE)
    direct = {
        n: compare.old.doublet(*(refs[n]["lines"][k]["direct_eV"] for k in xes.LINES))
        for n in NAMES
    }
    values = {
        k: {n: old["energies_eV"][m][n] for n in NAMES}
        for k, m in (("NIST", "NIST"), ("frozen", MAIN))
    }
    shifts = {}
    for key, (ns, _) in complete.SPACES.items():
        shifts[key] = {}
        values[key] = {}
        for name in NAMES:
            s = data["cases"][name][str(ns)]["parent"]
            row = reorganize(s, key)
            shifts[key][name] = row
            total = compare.combine(
                old["energies_eV"][key][name], row["photon_delta_eV"]["all"]
            )
            # Reconstruct each photon from the earlier non-particle ledger
            # and the independently computed total doubles differences.
            p = {h: kl.se.Pole(**v) for h, v in terms[name][key]["terms_Ha"].items()}
            cost = {
                h: row["holes_eV"][h]["relaxed_cost"]
                - EV * (v.closed - v.scalar + v.open_pv)
                for h, v in p.items()
            }
            rebuilt = compare.combine(
                old["energies_eV"]["previous"][name], photon(cost)
            )
            np.testing.assert_allclose(
                list(total.values()), list(rebuilt.values()), rtol=0, atol=1e-8
            )
            values[key][name] = total
    errors, scores = {}, {}
    for key, v in values.items():
        errors[key], scores[key] = compare.score(v, direct)
    changes = {
        key: {n: compare.combine(rows[n], values[MAIN][n], -1) for n in NAMES}
        for key, rows in values.items()
        if key in complete.SPACES and key != MAIN
    }
    numerical = all(
        abs(r[k]) < 0.01
        for drift in changes.values()
        for r in drift.values()
        for k in FIELDS
    )
    a, b = errors[MAIN]["Ca"], errors["frozen"]["Ca"]
    ca_gate = bool(
        abs(a["centroid"]) <= 0.5 * abs(b["centroid"])
        and all(abs(a[k]) < abs(b[k]) for k in xes.LINES)
        and abs(a["splitting"]) <= abs(b["splitting"]) + 0.01
    )
    beats = {
        m: bool(
            numerical and all(scores[MAIN][k] < scores[m][k] for k in compare.old.GATES)
        )
        for m in ("frozen", "NIST")
    }
    charge = {}
    for name in VALENCE:
        charge[name] = {}
        for n, cases in data["cases"][name].items():
            df = {
                label: photon({h: v[h]["terms_Ha"]["DF"] * EV for h in HOLES})
                for label, v in cases.items()
            }
            df["delta"] = compare.combine(df["stripped"], df["parent"], -1)
            charge[name][n] = df
    from docs.nist_next import ca_edges

    return dict(
        extra=ca_edges.score(data, terms, values),
        frozen_limit_Ha=maxerr,
        direct_eV=direct,
        energies_eV=values,
        changes_eV=changes,
        numerical_pass=numerical,
        ca_accuracy=ca_gate,
        beats=beats,
        errors_eV=errors,
        metrics=scores,
        shifts=shifts,
        charge_eV=charge,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()
    if args.replay:
        data = compare.read(args.output)
        if summarize(data) != data["score"]:
            raise ValueError("score drift")
    else:
        data = run(args.workers)
        try:
            data["score"] = summarize(data)
        finally:
            args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(data["timing"], data["score"]["metrics"][MAIN])
