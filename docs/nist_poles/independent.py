"""Score sealed 4f14 predictions and the separate, post-unblinding controls."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from atomx.constants import HARTREE_EV
from docs.nist_p0 import compare
from docs.nist_poles import blind, feedback
from docs.non_xas import xes

FROZEN = "972b2323b536d5d0c680cf7a3c84596458db1601511143454d52f3a49c1cf279"
TABLES = {
    "Hg": "2c0e90295a1dd15a3b56bfd971794b92e6e7a226f69b5a16d6421db0222154a2",
    "Yb": "df543bdc20d057df8c5190c0f10d000d00d68e81d50081d3cdb1112cfa2fd4e5",
}
OUT = blind.HERE / "independent.json"
CA = blind.HERE / "ca.json"
RATIO = dict(
    value=0.1228,
    uncertainty=0.006,
    source="https://doi.org/10.1016/j.radphyschem.2006.04.003",
    locator="Table 2, Z=20 Ca, present work, powder samples; Si(Li)",
)


def read_tables(folder):
    refs = {}
    for name, digest in TABLES.items():
        path = folder / f"{name}.tsv"
        raw = path.read_text().splitlines()
        if xes.digest(path) != digest or raw[4].split("\t")[2:7] != [
            "Trans.",
            "Theory (eV)",
            "Unc. (eV)",
            "Direct (eV)",
            "Unc. (eV)",
        ]:
            raise ValueError("wrong NIST export")
        lines = {}
        for r in csv.reader(raw[5:], delimiter="\t"):
            if len(r) < 3 or r[2] not in xes.LINES:
                continue
            if (
                len(r) != 13
                or r[0] != name
                or r[1]
                or r[11]
                or not r[12]
                or r[2] in lines
            ):
                raise ValueError("ambiguous line")
            lines[r[2]] = dict(
                theory_eV=float(r[3]),
                theory_unc_eV=float(r[4]),
                direct_eV=float(r[5]),
                direct_unc_eV=float(r[6]),
                ref=r[12],
                blend=r[11],
            )
        refs[name] = dict(url=xes.URL.format(name), sha256=digest, lines=lines)
    return refs


def increments(row, ref, ns):
    if "failure" in row:
        raise ArithmeticError(row["failure"])
    dc, b = row["reference_Ha"]
    init, end = row["original"], row["endpoint"]
    if (
        not 0 <= row["residual"] <= 1e-9
        or not 0 <= row["update"] <= 1e-8
        or row["nucleus"] != ref["nucleus"]
        or not 0 < row["peak_KiB"] < 3 * 1024**2
        or not abs(init["dbsr_Ha"] - b) < 1e-9
    ):
        raise ValueError("reference mismatch")
    start = init["frozen_terms_Ha"]
    if ns == "120":
        if init["spinor_sha256"] != ref["spinor_sha256"]:
            raise ValueError("spinor changed")
        v = ref["terms_Ha"]
        np.testing.assert_allclose(
            [dc, b, start["vp"], start["wk"], start["shabaev"]],
            [v["DF"], v["Breit"], v["VP"], ref["wk_Ha"], ref["shabaev_Ha"]],
            atol=1e-9,
            rtol=0,
        )
    trials = row["trials"]
    full = trials["full"]
    for label, scale in (("zero", 0.0), ("half", 0.5), ("full", 1.0)):
        t = trials[label]
        if not (
            0 <= t["gradient_Ha"] < 1e-7
            and 0 <= t["gram"] < 1e-7
            and 0.99 <= t["minimum_retained"] <= 1 + 1e-7
            and t["dimension"] == full["dimension"]
            and t["occupied_rotations"] == full["occupied_rotations"] > 0
            and abs(
                t["response_Ha"] - ((t["dc_Ha"] - dc) + scale * (t["breit_Ha"] - b))
            )
            < 1e-12
        ):
            raise ValueError("unsolved magnetic response")
    if not (
        trials["zero"]["angle_norm"] == 0
        and abs(trials["zero"]["response_Ha"]) < 1e-8
        and abs(end["dbsr_Ha"] - full["breit_Ha"]) < 1e-9
    ):
        raise ValueError("endpoint error")
    derivative = row["derivative"]
    fd = np.dot([1, -8, 8, -1], derivative["values_Ha"]) / (12e-4)
    diff = abs(fd - derivative["analytic_Ha"])
    integral = (
        sum(
            w * (trials[k]["breit_Ha"] - b)
            for w, k in zip((1, 4, 1), ("zero", "half", "full"), strict=True)
        )
        / 6
    )
    defect = integral - full["response_Ha"] + trials["zero"]["response_Ha"]
    delta = {k: end["frozen_terms_Ha"][k] - start[k] for k in ("shabaev", "vp", "wk")}
    return dict(
        magnetic_Ha=full["response_Ha"],
        radiative_Ha=delta,
        path_error_Ha=defect,
        derivative_error_Ha=diff.tolist(),
        passed=bool(
            diff[0] < 2e-6
            and diff[1] < 2e-8
            and abs(defect) < 1e-7
            and abs(sum(derivative["analytic_Ha"])) <= full["gradient_Ha"] + 1e-12
        ),
    )


def panel(refs, data, magnetic):
    if (
        refs.keys() != blind.PANEL.keys()
        or magnetic["cases"].keys() != refs.keys()
        or magnetic["sources"] != feedback.sources()
        or blind.replay(data) != data["report"]
    ):
        raise ValueError("changed panel")
    direct = {}
    predictions = {
        k: {} for k in ("theory", "sealed", "static", "static_and_radiative")
    }
    increments_Ha = {}
    shifts = {}
    for n, d in refs.items():
        if (
            d["url"] != xes.URL.format(n)
            or d["sha256"] != TABLES[n]
            or set(d["lines"]) != set(xes.LINES)
            or any(
                line["ref"] != "1d"
                or line["blend"]
                or not all(
                    0 < line[k] < np.inf
                    for k in (
                        "direct_eV",
                        "theory_eV",
                        "direct_unc_eV",
                        "theory_unc_eV",
                    )
                )
                for line in d["lines"].values()
            )
        ):
            raise ValueError("changed references")
        for table, key in ((predictions["theory"], "theory_eV"), (direct, "direct_eV")):
            table[n] = compare.old.doublet(*(d["lines"][h][key] for h in xes.LINES))
        sealed = predictions["sealed"][n] = data["report"][n]["prediction_eV"]
        shifts[n] = {}
        increments_Ha[n] = {}
        for ns in ("120", "160"):
            values = increments_Ha[n][ns] = {
                h: increments(magnetic["cases"][n][ns][h], data["cases"][n][h], ns)
                for h in ("K", "L2", "L3")
            }
            shifts[n][ns] = {}
            for key in ("static", "static_and_radiative"):
                dx = {
                    h: v["magnetic_Ha"]
                    + (sum(v["radiative_Ha"].values()) if key != "static" else 0.0)
                    for h, v in values.items()
                }
                shift = shifts[n][ns][key] = compare.old.doublet(
                    *((dx["K"] - dx[h]) * HARTREE_EV for h in ("L2", "L3"))
                )
                if ns == "120":
                    predictions[key][n] = compare.combine(sealed, shift)
    errors = {}
    metrics = {}
    for k, v in predictions.items():
        errors[k], metrics[k] = compare.score(v, direct)
    spread = max(
        abs(d["120"][key][h] - d["160"][key][h])
        for d in shifts.values()
        for key in d["120"]
        for h in d["120"][key]
    )
    gates = ("mae_eV", "max_eV", "split_mae_eV")
    valid = all(
        v["passed"]
        for ns in increments_Ha.values()
        for d in ns.values()
        for v in d.values()
    )
    return dict(
        response_verified=valid,
        jointly_better={
            k: bool(
                (k == "sealed" or valid)
                and all(v[g] < metrics["theory"][g] for g in gates)
            )
            for k, v in metrics.items()
            if k != "theory"
        },
        predictions_eV=predictions,
        errors_eV=errors,
        metrics=metrics,
        shifts_eV=shifts,
        increments_Ha=increments_Ha,
        signed_gap_sensitivity={
            k: compare.sensitivity({"unclipped": v, "NIST": errors["theory"]}, refs)
            for k, v in errors.items()
            if k != "theory"
        },
        increment_spread_eV=spread,
    )


def calcium(row):
    """Integrate theoretical branches before detector convolution, including weak modes."""
    a = row["areas"]
    if (
        set(a)
        != set(
            [
                "L1_E1",
                "L3_E1",
                "L3_M2",
                "L5_M2",
                "T1_M1",
                "T3_M1",
                "S1_M1",
                "S3_M1",
                "M1_E1",
                "M3_E1",
                "M3_M2",
                "M5_M2",
                "V1_M1",
                "V3_M1",
                "V3_E2",
                "V5_E2",
                "V5_M3",
            ]
        )
        or not 0 < row["yield_integral"] <= 1
        or a["L1_E1"] + a["L3_E1"] <= 0
        or not all(0 <= v <= 1 for v in a.values())
        or abs(sum(a.values()) - row["yield_integral"]) > 1e-8
    ):
        raise ValueError("incomplete branch partition")
    alpha = sum(v for k, v in a.items() if k[0] in "TL")
    beta = sum(v for k, v in a.items() if k[0] in "SMV")
    e1 = (a["M1_E1"] + a["M3_E1"]) / (a["L1_E1"] + a["L3_E1"])
    return dict(
        alpha=alpha,
        beta=beta,
        ratio=beta / alpha,
        e1_ratio=e1,
        excluding_outer=sum(v for k, v in a.items() if k[0] in "SM") / alpha,
        error=beta / alpha - RATIO["value"],
    )


def replay(refs):
    if xes.digest(blind.RAW) != FROZEN:
        raise ValueError("sealed archive changed")
    result = panel(refs, compare.read(blind.RAW), compare.read(feedback.OUT))
    spectra = compare.read(CA)["cases"]["200"]["spectra"]
    return dict(
        source=xes.digest(Path(__file__)),
        sealed=FROZEN,
        refs=refs,
        report=result,
        ca_source=xes.digest(CA),
        measurement=RATIO,
        calcium={k: calcium(spectra[k]) for k in ("previous_3", "refined_3")},
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tables", type=Path)
    args = ap.parse_args()
    if args.tables:
        OUT.write_text(
            json.dumps(replay(read_tables(args.tables)), allow_nan=False, indent=1)
            + "\n"
        )
    saved = compare.read(OUT)
    if saved != replay(saved["refs"]):
        raise ValueError("archive changed")
    print(saved["report"]["metrics"], saved["calcium"])
