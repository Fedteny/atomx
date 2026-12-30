"""Re-score the L-edge archive and match CORE65 lines. No raw scans in output."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TIER = HERE.parent / "spectra_tier2"
CROSS_SHA = "41c049681f3c1a696621b922ff779a0b0ae8d01334855ab0b732242f648de652"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def curves_hash(x, y):
    return hashlib.sha256(np.stack([x, y]).astype("<f8").tobytes()).hexdigest()


def l_edges():
    from scripts import fp_xas_crosscheck_all as raw

    checkpoint = raw.OUT / "crosscheck_all.json"
    if digest(checkpoint) != CROSS_SHA:
        raise ValueError("different L-edge archive")
    src = json.loads(checkpoint.read_text())["results"]
    rows = []
    for exp, ref in zip(raw.EXPERIMENTS, src, strict=True):
        name, label = exp["compound"], exp["label"]
        if any(exp[k] != ref[k] for k in ("compound", "label", "kind", "source")):
            raise ValueError("changed L-edge registry")
        window = raw.WINDOWS[name]
        if exp["kind"] == "f2":
            window = dict(window, post=(734.0, 745.0))
        x, y = exp["loader"]()
        obs = raw.extract(x, y, window, label=label, source=exp["source"])
        models = raw.theory_curves(name)
        if models.keys() != {k for k, v in ref.items() if isinstance(v, dict)}:
            raise ValueError("different set of methods")
        row = dict(
            material=name,
            scan=label,
            observation=curves_hash(x, y),
            variant=raw.ATOMX_MODEL.get(name, "FP-Aci"),
            methods={},
        )
        for key, (e, mu) in models.items():
            scores = raw.score_against(
                np.asarray(obs["energy_eV"]), np.asarray(obs["mu"]), e, mu, window
            )
            # The legacy L2_minus_L3_th uses the experimental L3 peak. Do
            # not promote it to an independent theoretical splitting.
            for field in ("pearson_r", "branching_exp", "branching_th", "shift_eV"):
                if scores[field] != ref[key][field]:
                    raise ArithmeticError(
                        (name, label, key, field, scores[field], ref[key][field])
                    )
            row["methods"]["atomx" if key.startswith("atomx_") else key] = dict(
                r=scores["pearson_r"],
                shift=scores["shift_eV"],
                branching_error=round(
                    abs(scores["branching_exp"] - scores["branching_th"]), 4
                ),
                curve=curves_hash(e, mu),
            )
        rows.append(row)
    if len(rows) != 22:
        raise ValueError("expected all 22 L-edge records")
    return rows


def read_s1(text, sites):
    """Read printed BEs and the separately rounded signed deviations."""
    block = text.split("Table S1: Core-level binding energies", 1)[1].split(
        "Table S2:", 1
    )[0]
    rows = {}
    for line in block.replace("−", "-").splitlines():
        for name, atom in sites:
            pattern = rf"^{re.escape(name)}\s+.*?\s+{atom}1s\s+"
            match = re.match(pattern, line.strip())
            if not match:
                continue
            if (name, atom) in rows:
                raise ValueError("duplicate CORE65 line")
            values = np.array(line.strip()[match.end() :].split()[:7], dtype=float)
            if values.size != 7 or not np.isfinite(values).all():
                raise ValueError("malformed CORE65 line")
            be, printed, experiment = values[:6:2], values[1:6:2], values[-1]
            np.testing.assert_allclose(experiment, sites[name, atom], atol=1e-9, rtol=0)
            np.testing.assert_allclose(be - experiment, printed, atol=0.011, rtol=0)
            rows[name, atom] = be - experiment, printed
    if rows.keys() != sites.keys():
        raise ValueError("incomplete CORE65 subset")
    return rows


def xps(pdf):
    main, alternative = (
        json.loads((TIER / "xps" / f"{name}.json").read_text())
        for name in ("core65", "basis")
    )
    if digest(pdf) != main["table_sha256"] or alternative["baseline_sha256"] != digest(
        TIER / "xps/core65.json"
    ):
        raise ValueError("CORE65 input identity changed")
    sites = {
        (name, atom): hole["experiment_eV"]
        for name, entry in main["molecules"].items()
        for atom, hole in entry["holes"].items()
    }
    if len(sites) != 14 or len(main["molecules"]) != 9:
        raise ValueError("wrong selection")
    table = read_s1(
        subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"], text=True),
        sites,
    )

    def errors(case):
        result = []
        for (name, atom), obs in sites.items():
            entry = case["molecules"][name]
            hole = entry["holes"][atom]
            assert (
                entry["cas"] == main["molecules"][name]["cas"]
                and hole["experiment_eV"] == obs
            )
            value = (hole["energy_Ha"] - entry["initial"]["energy_Ha"]) * main[
                "HARTREE_EV"
            ]
            np.testing.assert_allclose(value, hole["binding_eV"], atol=1e-9, rtol=0)
            result.append(value - obs)
        return np.array(result)

    methods = ["atomx", "atomx_s", "SCF", "evGW0", "G0W0"]
    by_be, by_dev = np.array([table[k] for k in sites]).transpose(1, 0, 2)
    values = np.column_stack([errors(main), errors(alternative), by_be])
    names = np.array([name for name, _ in sites])
    # Archive only derived summaries from S1. The originals remain at ACS.
    summary = {}
    for i, method in enumerate(methods):
        v = np.abs(values[:, i])
        summary[method] = dict(
            mae=float(v.mean()),
            max_error=float(v.max()),
            molecule_mae=float(
                np.mean([v[names == n].mean() for n in sorted(set(names))])
            ),
            printed_error_mae=None if i < 2 else float(abs(by_dev[:, i - 2]).mean()),
        )
    return summary


def collect(pdf):
    root = HERE.parents[1]
    paths = [
        Path(__file__).resolve(),
        *(
            root / "scripts" / f"{s}.py"
            for s in (
                "fp_xas_crosscheck_all",
                "fp_xas_crosscheck_kyushu",
                "fp_xas_experiment_features_ext",
                "fp_xas_experiment_features",
                "fp_xas_score",
            )
        ),
        root / "src/atomx/reference_data/soft_xray_l_edge.py",
        TIER / "xps/core65.json",
        TIER / "xps/basis.json",
    ]
    hashes = {str(p.relative_to(root)): digest(p) for p in paths}
    result = dict(
        sources=hashes,
        table_sha256=digest(pdf),
        crosscheck_sha256=CROSS_SHA,
        xps=xps(pdf),
        edges=l_edges(),
    )
    if hashes != {str(p.relative_to(root)): digest(p) for p in paths}:
        raise ArithmeticError("source changed")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = collect(args.pdf)
    print(data["xps"], len(data["edges"]))
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
