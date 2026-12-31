"""Fixed Direct mask, centroid / signed interval tests, and numerical controls."""

import argparse
import json
from pathlib import Path

from atomx.constants import HARTREE_EV
from docs.nist_p0 import complete, kl
from docs.nist_spin import compare as old
from docs.non_xas import xes

HERE = kl.HERE


def read(path):
    return json.loads(path.read_bytes())


def pair(shifts):
    return old.doublet(*((shifts[k] - shifts["K"]) * HARTREE_EV for k in ("L2", "L3")))


def combine(a, b, factor=1):
    return old.doublet(*(a[k] + factor * b[k] for k in xes.LINES))


def parts(row):
    poles = {k: kl.se.Pole(**v) for k, v in row["terms_Ha"].items()}
    out = {
        key: pair({k: getattr(p, key) for k, p in poles.items()})
        for key in ("particle", "closed", "open_pv", "scalar", "beyond_spherical")
    }
    out["non_scalar_closed"] = combine(out["closed"], out["scalar"], -1)
    out["unsubtracted"] = combine(out["beyond_spherical"], out["scalar"])
    out["without_open"] = combine(out["beyond_spherical"], out["open_pv"], -1)
    return out


def score(rows, target):
    errors = {n: combine(v, target[n], -1) for n, v in rows.items() if n in target}
    return errors, old.score(errors)


def changes(energies, widths, main, checks):
    out = {}
    for key in checks:
        drifts = {
            n: combine(energies[key][n], v, -1) for n, v in energies[main].items()
        }
        out[key] = {
            k: max(abs(v[k]) for v in drifts.values())
            for k in next(iter(drifts.values()))
        }
        out[key]["width"] = max(
            abs(widths[key][n][s] - v[s]) for n, v in widths[main].items() for s in v
        )
    return out


def sensitivity(errors, references):
    """Paired MAE difference under bounded displacement of each Direct reference.

    |a−x|−|b−x| is monotone or flat in x, so independent extrema use
    interval endpoints. These are deterministic stress tests, not CIs.
    """
    limits = []
    by_element = {}
    for n, row in errors["unclipped"].items():
        gaps = []
        for line in xes.LINES:
            a, b = row[line], errors["NIST"][n][line]
            u = references[n]["lines"][line]["direct_unc_eV"]
            if not 0 <= u < float("inf"):
                raise ValueError("invalid Direct uncertainty")
            limits.append(sorted(abs(a - x) - abs(b - x) for x in (-u, u)))
            gaps.append(abs(a) - abs(b))
        by_element[n] = sum(gaps) / len(gaps)
    leave_one_out = {
        k: sum(v for n, v in by_element.items() if n != k) / (len(by_element) - 1)
        for k in by_element
    }
    return dict(
        atomx_minus_nist_MAE_eV=sum(by_element.values()) / len(by_element),
        by_element_eV=by_element,
        omit_one_element_eV=leave_one_out,
        independent_direct_range_eV=[
            sum(x) / len(x) for x in zip(*limits, strict=True)
        ],
    )


def summarize(rows, extra, baseline, refs):
    previous = baseline["energies_eV"]["all_shabaev"]
    theory = baseline["energies_eV"]["NIST"]
    direct = {}
    for name in xes.PANEL:
        lines = refs[name]["lines"]
        if any(
            lines[k]["blend"] != ("KL2,3" if name == "Ne" else "") for k in xes.LINES
        ):
            raise ValueError("unexpected experimental mask")
        if name != "Ne":
            direct[name] = old.doublet(*(lines[k]["direct_eV"] for k in xes.LINES))
    energies = {"NIST": theory, "previous": previous, "neutral": {}}
    widths = {}
    shifts = {}
    for name, grids in rows["cases"].items():
        eps = grids["160"]["eps_Ha"]
        energies["neutral"][name] = pair(
            {k: eps[label] for k, label in kl.LABELS.items()}
        )
        models = {k: v for d in grids.values() for k, v in d["models"].items()}
        if extra:
            models.update(extra["cases"][name])
        for key, d in models.items():
            delta = parts(d)
            shifts.setdefault(key, {})[name] = delta
            widths.setdefault(key, {})[name] = {
                s: p["width"] * HARTREE_EV for s, p in d["terms_Ha"].items()
            }
            energies.setdefault(key, {})[name] = combine(
                previous[name], delta["beyond_spherical"]
            )
            if key == "primary":
                for term in (
                    "unsubtracted",
                    "without_open",
                    "particle",
                    "non_scalar_closed",
                    "open_pv",
                ):
                    energies.setdefault(term, {})[name] = combine(
                        previous[name], delta[term]
                    )
    numerical = {"primary": changes(energies, widths, "primary", list(kl.SPACES)[1:])}
    if extra:
        numerical["unclipped"] = changes(
            energies, widths, "unclipped", list(complete.SPACES)[1:]
        )
    errors, metrics, vs_theory = {}, {}, {}
    for key, values in energies.items():
        errors[key], m = score(values, direct)
        _, vs_theory[key] = score(values, theory)
        m["lower_than_nist_lines"] = sum(
            int(abs(v[k]) < abs(errors["NIST"][n][k]))
            for n, v in errors[key].items()
            for k in xes.LINES
        )
        metrics[key] = m
    for main, drifts in numerical.items():
        m = metrics[main]
        m["numerical_pass"] = all(
            v[k] < 0.01 for v in drifts.values() for k in (*xes.LINES, "splitting")
        )
        for target in ("previous", "NIST"):
            m["beats_" + target] = bool(
                m["numerical_pass"]
                and all(m[k] < metrics[target][k] for k in old.GATES)
            )
    return dict(
        vs_direct=metrics,
        max_changes_eV=numerical,
        sensitivity=sensitivity(errors, refs) if extra else None,
        direct_error_eV=errors,
        vs_theory=vs_theory,
        energies_eV=energies,
        shifts_eV=shifts,
        widths_eV=widths,
    )


def run(*, extended=True):
    source = old.run()
    prior = old.HERE / "comparison.json"
    if source != read(prior):
        raise ValueError("previous panel drift")
    rows = kl.validate(read(HERE / "kl.json"))
    extra = complete.validate(read(HERE / "complete.json"), rows) if extended else None
    ref = xes.HERE / "nist.json"
    out = summarize(rows, extra, source, read(ref))
    paths = [Path(__file__).resolve(), prior, ref, HERE / "kl.json"]
    if extended:
        paths.append(HERE / "complete.json")
    out["sources"] = {str(p.relative_to(xes.ROOT)): xes.digest(p) for p in paths}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--extended",
        action="store_true",
        help="include separate energy-untruncated checks",
    )
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    result = run(extended=args.extended)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for key, v in result["vs_direct"].items():
        print(
            key,
            *(
                round(v[k], 6)
                for k in (*old.GATES, "centroid_mae_eV", "lower_than_nist_lines")
            ),
        )
