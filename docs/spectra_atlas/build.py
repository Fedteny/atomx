"""Build the offline spectrum viewer from the reviewed tables and frozen scores."""

import html
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TIER = HERE.parent / "spectra_tier2"
METHODS = ("atomx", "OCEAN", "FEFF10")


def read(path):
    return json.loads(path.read_text())


def table():
    rows = []
    section = ""
    for line in (HERE / "README.md").read_text().splitlines():
        if line.startswith("## "):
            section = line[3:]
        if not line.startswith(("|同测|", "|实验|", "|外码|", "|待验|")):
            continue
        row = line.split("|")[1:-1]
        if len(row) != 6:
            raise ValueError(line)
        rows.append([section, *row])
    return rows


def groups(edges):
    paired = [
        r
        for r in edges
        if r["variant"] == "FP-Aci" and set(r["methods"]) == set(METHODS)
    ]
    result = []
    for key, entries in [
        ("三方配对", paired),
        ("排除 BL-11", [r for r in paired if not r["scan"].startswith("BL-11")]),
        ("Kyushu TEY", [r for r in paired if r["scan"].startswith("Kyushu")]),
    ]:
        measures = {}
        for field in ("r", "branching_error"):
            a = np.array([[r["methods"][m][field] for m in METHODS] for r in entries])
            if not np.isfinite(a).all():
                raise ValueError("nonfinite score")
            wins = (a[:, 0, None] - a[:, 1:]) * (1 if field == "r" else -1) > 0
            measures[field] = dict(means=a.mean(0).tolist(), wins=wins.sum(0).tolist())
        result.append(
            dict(
                label=key,
                count=len(entries),
                indices=[edges.index(e) for e in entries],
                **measures,
            )
        )
    return result


def cu():
    from scripts import cu_k_heldout as held
    from scripts import cu_k_validation as val

    ref = read(TIER / "satellites/feff_control.json")["scores"]
    frozen = read(TIER / "heldout/report.json")["cases"]
    scores = read(TIER / "kgrid/scores.json")["scores"]
    cases = {
        name: (row["atomx"], row["candidate"], row["feff"]) for name, row in ref.items()
    }
    observations, curves = held.inputs()
    graph = {}
    for name, y in observations.items():
        row = frozen[name]["scores"]
        keys = ("atomx_kernel", "feff_kernel", "feff")
        for key in keys:
            actual = val.score(curves[key], y)
            for field, value in actual.items():
                np.testing.assert_allclose(value, row[key][field], atol=1e-9, rtol=0)
        cases["nsls91_" + name] = tuple(row[k] for k in keys)
        graph[name] = (
            np.stack([held.K, y, *[curves[k] * held.K**2 for k in keys]])
            .round(7)
            .tolist()
        )
    if scores.keys() != cases.keys() or len(cases) != 17:
        raise ValueError("incomplete Cu evidence")
    for name, (candidate, _, _) in cases.items():
        for k in ("R", "high_R"):
            np.testing.assert_allclose(scores[name][k], candidate[k], atol=1e-9, rtol=0)
    return dict(
        cases={
            n: [[row[k] for row in values] for k in ("R", "high_R")]
            for n, values in cases.items()
        },
        graph=graph,
    )


def nio():
    from scripts import tier2_nio_loss as ni

    base = TIER / "exafs/nio/loss"
    data = read(base / "report.json")
    path = base / "prediction.csv"
    if (
        ni.digest(path) != data["prediction_sha256"]
        or ni.evaluate(path) != data["scores"]
    ):
        raise ValueError("NiO scan replay mismatch")
    labels = ["elastic_full", "loss_full", "dynamic_full", "feff10"]
    return {k: data["scores"][k]["main"] for k in labels}


def measured_panels():
    """Retain the first La prediction and add the expanded TDA on identical counts."""
    from scipy.integrate import trapezoid

    from docs.non_xas import compare, rixs

    original = read(HERE.parent / "non_xas/comparison.json")["panels"]
    expanded = read(HERE.parent / "nist_spin/la.json")
    model = expanded["ns100_100Ha"]["n45_TDA"]["decay"]
    panels = []
    for tag, (meta, x, y) in rixs.films(rixs.records()).items():
        scan = expanded["films"]["scans"][tag]
        if any(scan[k] != meta[k] for k in ("id", "sha256", "data_sha256")):
            raise ValueError("RIXS experiment changed")
        curves = [y]
        for m in (model, rixs.LIU):
            curves.append(
                rixs.profile(x, m["d1_eV"], m["splitting_eV"], m["ratio"], rixs.FWHM)
            )
        panel = compare.window(
            f"La RIXS · {tag.upper()} · n=4,5 孔",
            x,
            *(a / trapezoid(a, x) for a in curves),
            ["实验", "atomx 扩展 TDA", "LaAlO₃ 参照"],
            "能量损失 (eV)",
        )
        np.testing.assert_allclose(
            panel["R"],
            [
                scan["scores"][k]["absolute"]["R"]
                for k in ("n45_TDA", "LaAlO3_transfer")
            ],
            atol=6e-8,
            rtol=0,
        )
        panels.append(panel)
    prior = original[6:]
    for panel in prior:
        panel["label"] = panel["label"].replace("面积归一", "仅 5p 孔")
    return original[:6] + panels + prior


def payload():
    matched = read(HERE / "matched.json")
    edges = matched["edges"]
    sub = groups(edges)
    if [g["count"] for g in sub] != [19, 11, 4] or len(edges) != 22:
        raise ValueError("L-edge sample changed")
    trimmed = [
        dict(
            name=e["material"],
            scan=e["scan"],
            variant=e["variant"],
            methods={
                name: [r["r"], r["branching_error"], r["shift"]]
                for name, r in e["methods"].items()
            },
        )
        for e in edges
    ]
    rows = table()
    counts = Counter(r[1] for r in rows)
    fe = read(HERE / "fe17.json")
    np.testing.assert_allclose(
        fe["ratio"], fe["window"][0]["f"] / fe["window"][1]["f"], rtol=1e-12
    )
    xps = []
    for name, method in (
        ("atomx", "atomx"),
        ("atomx · s 去收缩", "atomx_s"),
        ("文献 ΔSCF", "SCF"),
        ("文献 evGW₀", "evGW0"),
        ("文献 G₀W₀", "G0W0"),
    ):
        xps.append(dict(name=name, **matched["xps"][method]))
    return dict(
        rows=rows,
        panels=measured_panels(),
        counts=counts,
        groups=sub,
        edges=trimmed,
        cu=cu(),
        nio=nio(),
        fe=fe["ratio"],
        xps=xps,
    )


def inline(text):
    """Render only local or HTTPS links from the reviewed Markdown table."""

    def render(match):
        label, href = match.groups()
        if not href.startswith("https://"):
            p = (HERE / href).resolve()
            if not p.is_relative_to(HERE.parent) or not p.is_file():
                raise ValueError(href)
        return f'<a href="{href}" target="_blank" rel="noopener">{label}</a>'

    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", render, html.escape(text))


def page():
    data = payload()
    data["rows"] = [[inline(v) for v in r] for r in data["rows"]]
    source = (HERE / "view.html.in").read_text()
    tag = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("</", "<\\/")
    return source.replace("@@DATA@@", tag)


if __name__ == "__main__":
    (HERE / "index.html").write_text(page())
