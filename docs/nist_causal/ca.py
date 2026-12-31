"""Ca continuum comparison and experiment gates. Read only the sealed JSON by default."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from docs.nist_causal import ca_channels as hub
from docs.nist_causal import ca_dyson, ca_photons, ca_reduction
from docs.nist_dynamics import ca
from docs.nist_poles import ca_states, independent

OUT = Path(__file__).with_suffix(".json")


def sources():
    return (
        ca_photons.sources()
        | ca_dyson.sources()
        | {
            str(path.relative_to(hub.ROOT)): hub.digest(path)
            for path in (Path(__file__).resolve(), Path(independent.__file__).resolve())
        }
    )


def ledger(folder=None):
    """List the removed neutral offsets and the full active orbital projector.

    When sealing a *trusted local* run compare all rows against the previous
    DF snapshot. Offline verification uses the frozen JSON alone.
    """
    fixed = ca.baseline()["cases"]
    active = set(ca.CORE) | {(4, -1)} | {(n, k) for n in (3, 4, 5) for k in (-3, 2)}
    offsets = {}
    for n in ("160", "200"):
        states = fixed[n]["states"]
        neutral = states["neutral"]["holes"]
        if folder is not None:
            actual = ca_states.get(folder, int(n), "neutral")["info"]["holes"]
            if actual != neutral:
                raise ValueError("neutral offsets drifted")
        for h in ca.old.LABELS:
            info = states[h]
            old = neutral[h]
            if folder is not None:
                state = ca_states.get(folder, int(n), h)
                if state["info"]["ledger_Ha"] != info["ledger_Ha"] or any(
                    set(b["waves"]) != active for b in state["blocks"].values()
                ):
                    raise ValueError("changed ledger or active complement")
            offsets[f"{n}-{h}"] = dict(
                spinor=info["spinor_sha256"],
                retained_Ha=info["ledger_Ha"],
                removed_shift_eV=old["shift_eV"],
                removed_width_eV=old["width_eV"],
            )
    return dict(orbitals=[list(a) for a in sorted(active)], offsets=offsets)


def check_space(parts, previous):
    table = parts["table"]
    states = table["states"]
    if (
        parts["sources"] != ca_reduction.sources()
        or table["sources"] != hub.sources()
        or states["sources"] != ca_states.sources()
        or states["hashes"].keys() != previous["states"]["hashes"].keys()
    ):
        raise ValueError("input drift")
    rows = parts["parts"]
    before = previous["decay"]["channels"]
    if rows.keys() != table["channels"].keys() or rows.keys() != before.keys():
        raise ValueError("missing hole")
    counts = {}
    for key, row in rows.items():
        target = table["channels"][key]
        grids = {"native", "refined"}
        if key in {"200-M2", "200-M3"}:
            grids.add("outer")
        if set(target["grids"]) != grids:
            raise ValueError("incomplete continuum controls")
        if target["roots"]["3"] != 176:
            raise ValueError("incomplete daughters")
        for grid, block in target["grids"].items():
            mesh = block["mesh"]
            if (
                mesh["insertion"] >= 1e-8
                or mesh["gram"] >= 1e-7
                or mesh["grid"] != before[key][grid]["mesh"]["grid"]
                or set(mesh["counts"]) != set(map(str, target["kappa"]))
            ):
                raise ValueError("continuum basis identity")
            for dep in (3,) if grid == "outer" else (2, 3):
                old = before[key][grid]["records"][str(dep)]
                for prefix in ("", "restricted_"):
                    group = row["records"][f"{prefix}{grid}_{dep}"]
                    if group.keys() != old.keys():
                        raise ValueError("missing initial states")
                    for name, entry in group.items():
                        if (
                            entry["size"] != len(old[name]["energy_Ha"])
                            or entry["width_min_eV"] < -1e-10
                            or entry["closed_minmax_diag_eV"][1] > 1e-10
                            or (prefix and entry["open_change_eV"] >= 1e-9)
                        ):
                            raise ValueError("wrong dispersion")
                        energies = np.array(entry["open_first_eV"])
                        energies[0] += sum(entry["closed_first_eV"])
                        if np.max(abs(energies - entry["full_first_eV"])) >= 1e-10:
                            raise ValueError("wrong closed shift")
        group = row["records"]["refined_3"]
        tally = sum(np.sum(list(c["counts"].values()), axis=0) for c in group.values())
        counts[key] = dict(
            parents=sum(c["size"] for c in group.values()),
            open=int(tally[0]),
            closed=int(tally[1]),
            crossing=int(tally[2]),
        )
    return counts


def check_probes(roots, parts):
    expected = {
        f"{k}-{g}-{d}"
        for k, row in parts.items()
        for g, d in (("native", 3), ("refined", 2), ("refined", 3), ("outer", 3))
        if (g == "refined" and d == 3)
        or (k.startswith("200-") and f"{g}_{d}" in row["records"])
    }
    if roots.keys() != expected:
        raise ValueError("incomplete Dyson controls")
    for k, row in roots.items():
        n, h, g, d = k.split("-")
        rec = parts[f"{n}-{h}"]["records"][f"{g}_{d}"][hub.MAIN[h]]
        probes = row["probes"]
        if (
            len({r["static_index"] for r in probes}) != len(probes)
            or sum(r["strength"] for r in probes) < 0.9 - 1e-12
            or abs(row["static_max"] - probes[0]["strength"]) > 1e-12
        ):
            raise ValueError("insufficient independent probes")
        for r in probes:
            if (
                "failure" in r
                or r["size"] != rec["size"]
                or not r["parent_overlap"] > 0.5
                or not r["trace"][-1][-1] < 1e-9
                or not r["FD_error"] < 1e-6
                or not r["optical"] < 1e-9
                or not r["minimum_loss_Ha"] >= -1e-10
                or not r["Z"] > 0
                or abs(r["Z"] * (1 - r["derivative"][0]) - 1) >= 1e-10
            ):
                raise ValueError("unverified Dyson root")


def replay(data):
    p = data["parts"]
    ph = data["photons"]
    dy = data["dyson"]
    digest = hashlib.sha256(json.dumps(p, allow_nan=False).encode()).hexdigest()
    if (
        data["sources"] != sources()
        or data["ledger"] != ledger()
        or ph["sources"] != ca_photons.sources()
        or dy["sources"] != ca_dyson.sources()
        or dy["parts_sha256"] != digest
        or ph["parts_sha256"] != digest
    ):
        raise ValueError("source or reduction drift")
    previous = json.loads(hub.reference.OUT.read_bytes())
    counts = check_space(p, previous)
    for key, ch in p["table"]["channels"].items():
        if ch["signature"] != data["ledger"]["offsets"][key]["spinor"]:
            raise ValueError("mismatched orbital identity")
    check_probes(dy["roots"], p["parts"])
    cases = ph["cases"]
    if set(cases) != {"160", "200"}:
        raise ValueError("incomplete radial checks")
    expected = {
        "native_2",
        "native_3",
        "refined_2",
        "refined_3",
        "restricted",
        "completed_open",
        "previous_3",
    }
    for n, case in cases.items():
        spectra = case["spectra"]
        if (
            set(spectra) != expected | ({"outer"} if n == "200" else set())
            or spectra.keys() != case["audits"].keys()
            or not case["radial_error"] < 1e-8
        ):
            raise ValueError("missing control")
        original = previous["cases"][n]["spectra"]["refined_3"]
        shifts = ca.previous.shifts(spectra["previous_3"], original)
        if not ca.previous.changes_ok(shifts, 1e-6, 1e-8):
            raise ValueError("changed previous prediction")
        labels = {
            k
            for hole in ca.HOLES
            for k in p["parts"][f"{n}-{hole}"]["records"]["refined_3"]
        }
        for tag, s in spectra.items():
            audits = case["audits"][tag]
            if set(audits) != labels or any(
                max(a.values()) >= 1e-8 for a in audits.values()
            ):
                raise ValueError("double counting")
            q = ca.previous.indicators(s)
            if not (
                min(q["width2"], q["width3"]) > 0
                and np.isfinite(list(q.values())).all()
                and abs(s["yield_integral"] + s["auger"] - 1) < 1e-8
                and s["sylvester_relative"] < 1e-8
            ):
                raise ValueError("invalid photon normalization")
            independent.calcium(s)
    result = ca.validation(cases, ca.baseline())
    rows = cases["200"]["spectra"]
    outer = ca.previous.shifts(rows["outer"], rows["refined_3"])
    ratios = {k: independent.calcium(v) for k, v in rows.items()}
    return dict(
        **result,
        counts=counts,
        outer_changes=outer,
        outer_pass=ca.previous.changes_ok(outer, 0.01, 0.001),
        ratios=ratios,
        ratio_reference=independent.RATIO,
        ratio_pass=abs(ratios["refined_3"]["error"])
        <= independent.RATIO["uncertainty"],
    )


def validate(data):
    if data["report"] != replay(data):
        raise ValueError("changed scores")
    return data["report"]


def matched(data):
    """Exact repeat comparison on one host. Skip clocks and timed state pickles."""
    channels = data["parts"]["table"]["channels"]
    return {
        "ledger": data["ledger"],
        "angular": {k: v["angular"] for k, v in channels.items()},
        "radial": {
            (k, grid): v["sha256"]
            for k, row in channels.items()
            for grid, v in row["grids"].items()
        },
        "matrices": {k: v["sha256"] for k, v in data["parts"]["parts"].items()},
        "spectra": {k: v["spectra"] for k, v in data["photons"]["cases"].items()},
        "probes": {k: v["probes"] for k, v in data["dyson"]["roots"].items()},
        "report": data["report"],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    action = ap.add_mutually_exclusive_group()
    action.add_argument("--save", type=Path, metavar="PRIVATE_DIRECTORY")
    action.add_argument("--compare", type=Path, metavar="PRIVATE_DIRECTORY")
    args = ap.parse_args()
    folder = args.save or args.compare
    if folder:
        run = {
            name: json.loads((folder / f"{name}.json").read_bytes())
            for name in ("parts", "photons", "dyson")
        }
        run["sources"] = sources()
        run["ledger"] = ledger(folder)
        run["report"] = replay(run)
        payload = json.dumps(
            run, allow_nan=False, default=ca.old._scalar, separators=(",", ":")
        )
        repeat = json.loads(payload)
        validate(repeat)
        if args.save:
            OUT.write_text(payload + "\n")
    archive = json.loads(OUT.read_bytes())
    result = validate(archive)
    if args.compare:
        check = matched(repeat)
        for key, expected in matched(archive).items():
            if expected != check[key]:
                raise ValueError(f"{key} changed between repeats")
        print("Exact repeat across all archived observables")
    print(result["scores"]["200"]["refined_3"])
    print(
        result["checks"],
        "numerical",
        result["numerical"],
        "outer",
        result["outer_pass"],
    )
