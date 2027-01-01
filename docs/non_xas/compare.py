"""Cross-check the scorecards against the measurement registry without fitting."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from atomx.reference_data.spectra import describe
from docs.non_xas import mesh, optics, rixs, scan, uks, xes, xfel, xps
from scripts.experimental_sources import non_xas
from scripts.experimental_spectra import records

HERE = Path(__file__).resolve().parent


def read(key):
    return json.loads((HERE / (key + ".json")).read_bytes())


def checked_source(filename, fingerprint):
    if optics.digest(HERE / filename) != fingerprint:
        raise ValueError(f"{filename} changed, check archived computation first")


def measurements(rows, digests):
    index = {m["id"]: (m, x, y) for m, x, y in rows}
    ids = []
    for load in (non_xas.iter_xps, non_xas.iter_xes, non_xas.iter_optics):
        for meta, x, y in load():
            # Later NIST extensions have their own Hamiltonians and scorecards.
            # Select the original elements by identity, never by iterator order.
            if load is non_xas.iter_xes and meta["element"] not in xes.PANEL:
                continue
            other, a, b = index[meta["id"]]
            if other != describe(meta, x, y)[0]:
                raise ValueError(f"metadata mismatch: {meta['id']}")
            np.testing.assert_array_equal(a, x)
            np.testing.assert_array_equal(b, y)
            ids.append(meta["id"])
    if len(set(ids)) != 29 or len(ids) != 29 or len(digests) != 4:
        raise ValueError("wrong expansion or loss sample count")
    for number, sha in digests.items():
        key = f"eelsdb-{number}"
        if index[key][0]["sha256"] != sha:
            raise ValueError("EELS scan mismatch")
        ids.append(key)
    return ids


def window(label, x, observed, predicted, reference, names, axis):
    if not np.all(np.diff(x) > 0) or np.shape([observed, predicted, reference]) != (
        3,
        len(x),
    ):
        raise ValueError("unmatched score grid")

    def ratio(y):
        return round(float((y - observed) @ (y - observed) / (observed @ observed)), 7)

    return dict(
        label=label,
        axis=axis,
        names=names,
        R=[ratio(predicted), ratio(reference)],
        series=np.round([x, observed, predicted, reference], 7).tolist(),
    )


def curves(scans, la, si):
    panels = []
    with (
        np.load(optics.ARCHIVE, allow_pickle=False) as small,
        np.load(mesh.ARCHIVE, allow_pickle=False) as big,
    ):
        nk, w = small["nk"], small["omega"]
        x = optics.coordinates(nk)[::-1]
        exp = (nk[::-1, 1] + 1j * nk[::-1, 2]) ** 2
        for n in (12, 8, 4):
            de = big[f"de{n}"] if n > 4 else small["de100"]
            strength = big[f"s{n}"] if n > 4 else small["weights100"].mean(axis=1)
            pred = np.interp(
                x, w, optics.paired(de, strength, w, float(small["volume"]))
            )
            other = big[f"ex{n}"][::-1]
            for attr, field in (("imag", "ε₂"), ("real", "ε₁")):
                values = (getattr(v, attr) for v in (exp, pred, other))
                chart = window(
                    f"Si {field} · {n}³",
                    x * optics.bo.EV_PER_HA,
                    *values,
                    ["实验", "atomx + ABACUS", "exciting"],
                    "光子能量 (eV)",
                )
                np.testing.assert_allclose(
                    chart["R"],
                    [si[str(n)][k][attr]["R"] for k in ("atomx", "exciting")],
                    rtol=0,
                    atol=6e-8,
                )
                panels.append(chart)
    for tag, (meta, x, y) in scans.items():
        if meta != la["scans"][tag]["source"]:
            raise ValueError("RIXS metadata drift")
        profiles = [y]
        for m in (la["ns100"]["pf100"], la["LaAlO3_transfer"]):
            profiles.append(
                rixs.profile(x, m["d1_eV"], m["splitting_eV"], m["ratio"], rixs.FWHM)
            )
        chart = window(
            f"La RIXS · {tag.upper()} · 面积归一",
            x,
            *(v / trapezoid(v, x) for v in profiles),
            ["实验", "atomx p/f", "LaAlO₃ 参照"],
            "能量损失 (eV)",
        )
        np.testing.assert_allclose(
            chart["R"],
            [
                la["scans"][tag]["scores"][k]["absolute"]["R"]
                for k in ("pf100", "LaAlO3_transfer")
            ],
            rtol=0,
            atol=6e-8,
        )
        panels.append(chart)
    return panels


def compare_xps():
    d = read("scan")
    checked_source("scan.py", d["script_sha256"])
    data = read("xps")
    labels = {
        (n, k): data["molecules"][n]["lines"][k]["experiment_eV"] for n, k in scan.SITES
    }
    items = {
        n: (n, m["cas"], None, m["initial"]["n_electrons"])
        for n, m in data["molecules"].items()
    }
    for key, expected in scan.RUNS.items():
        checked_source(key + ".json", d["input_sha256"][key])
        run = read(key)
        pred = scan.prediction(run, expected, items, labels)
        if pred is None:
            if key in d["metrics"] or run["failures"] != d["failures"][key]:
                raise ValueError("invalid partial prediction")
            continue
        stats = scan.metrics(pred - np.array(list(labels.values())))
        for name, value in stats.items():
            np.testing.assert_allclose(
                d["metrics"][key][name], value, atol=1e-10, rtol=0
            )
    if data["source_sha256"] != xps.sources():
        raise ValueError("unexpected XPS sources")
    spin = read("uks")
    checked_source("uks.py", spin["solver_sha256"])
    checked_source("scan3.json", spin["control_sha256"])
    diagnostic = uks.score(spin["molecules"], read("scan3"))
    return dict(
        spin_control=diagnostic,
        lines=d["lines"],
        metrics=d["metrics"],
        failures=d["failures"],
        original=data["score"]["methods"],
        grid_pass=d["grid_pass"],
        max_grid_change_eV=d["max_grid_change_eV"],
        beats_four_scan=d["scan4_leads_all_four_SCAN_columns"],
    )


def report():
    loss, la, ne = map(read, ("eels", "rixs", "xfel"))
    for name, digest in [
        ("eels", loss["sources"]["eels.py"]),
        ("rixs", la["script_sha256"]),
        ("xfel", ne["script_sha256"]),
    ]:
        checked_source(name + ".py", digest)
    rows = list(records())
    ids = measurements(rows, loss["experiment_sha256"])
    films = rixs.films(rows)
    ids.extend(v[0]["id"] for v in films.values())
    xr = xes.replay(read("xes"))
    si = mesh.report()
    old = read("mesh")
    for k in ("sources", "mesh_sha256", "raw"):
        if si[k] != old[k]:
            raise ValueError("optical source mismatch")
    checks = xfel.evaluate(ne["models"])
    np.testing.assert_allclose(
        checks["fraction_A"], ne["score"]["fraction_A"], rtol=1e-12
    )
    hbn = loss["hbn"]["5"]["models"]
    names = [
        "eels",
        "rixs",
        "xps",
        "scan",
        "scan3",
        "scan4",
        "uks",
        "nitrogen",
        "xes",
        "nist",
        "xfel",
        "optics",
        "mesh",
    ]
    return dict(
        baseline="57312b69",
        inputs={name: optics.digest(HERE / (name + ".json")) for name in names},
        matched_ids=sorted(ids),
        panels=curves(films, la, si["runs"]),
        XPS=compare_xps(),
        XES=dict(
            summary=xr["summary"], lower_error=xr["lower_error"], passed=xr["passed"]
        ),
        RIXS=dict(
            summary=la["summary"],
            passed=la["convergence"]["pf100"]["passed"]
            and la["summary"]["pf100"]["absolute_gate"],
        ),
        Optics=dict(
            scores=si["runs"],
            stable=si["stable"],
            passed=si["beats_exciting"] and all(si["stable"].values()),
        ),
        EELS=dict(
            hbn={k: v["scores"]["longitudinal"] for k, v in hbn.items()},
            cu=loss["cu"]["scores"]["all"],
            hbn_passed=loss["hbn_passed"],
            cu_passed=loss["cu"]["passed"],
        ),
        XFEL=dict(
            experimental=ne["experimental_anchors"]["observables"],
            xatom_comparison={
                k: [v["mean_TV"], v["mae_q"]] for k, v in ne["models"].items()
            },
            fraction_A=checks["fraction_A"],
            matched_charge_experiment=None,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = report()
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
