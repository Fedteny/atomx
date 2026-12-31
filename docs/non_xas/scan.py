"""Compare site-specific CORE65 XPS with external ΔSCF and coupled-cluster results."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np

from docs.non_xas import xps

SCAN_SHA = "ae2ff958ff17913c62e47f6ab985fdaa42581325e9c8a5b8697ba18e15a47036"
CC_SHA = "62563e344bbe2bc832a151c5c18f8d2920a151aa2af64ef656efad15d2c90d4a"
SCAN_COLUMNS = ("QZVP", "QZVP_uncontracted", "TZVP", "TZVP_uncontracted")
CC = "IP-CVS-EOM-CCSD*"
RUNS = {"xps": ("PBE0", 3), "scan3": ("SCAN", 3), "scan4": ("SCAN", 4)}
SITES = tuple((name, site) for name, group in xps.SITES.items() for site in group)
FORMULAS = {
    "C2H6": "ethane",
    "C2H4": "ethene",
    "C2H2": "ethyne",
    "CO2": "carbon dioxide",
    "CH3OCH3": "dimethyl ether",
    "HCOOH": "formic acid",
    "O3": "ozone",
    "N2": "nitrogen",
    "CH3CN": "acetonitrile",
}


def record(rows, key, values, experiment):
    """Match by name and site before inspecting any energy."""
    if key not in SITES or key in rows:
        raise ValueError(f"unknown or duplicate core site {key}")
    numbers = np.array(values, dtype=float)
    if not np.isfinite(numbers).all() or not (numbers > 0).all():
        raise ValueError("invalid binding energy")
    if numbers[0] != experiment[key]:
        raise ValueError(f"experiment mismatch at {key}")
    rows[key] = numbers[1:]


def scan_table(text, index, basis, experiment):
    """Jana and Herbert Tables S1, S2. Ignore all fractional-occupation columns."""
    head = f"Table S{index}: K-shell CEBEs for the CORE65 data set"
    if text.count(head) != 1:
        raise ValueError("missing SCAN table boundary")
    block = text.split(head)[1].split("\f", 1)[0]
    caption = " ".join(block.split())
    if (
        f"SCAN functional in conjunction with the conventional def2-{basis} basis set"
        not in caption
        or "∆SCF STM GSTM Shifted" not in caption
        or "Orbital " + " ".join(["normal uncontr."] * 4) not in caption
    ):
        raise ValueError("unexpected SCAN column ordering")
    rows = {}
    for line in block.splitlines():
        line = line.strip()
        for name in xps.SITES:
            if not line.startswith(name + " "):
                continue
            site, *numbers = re.split(r"\s+(?=\d+\.\d+\b)", line[len(name) :].strip())
            if len(numbers) != 9:
                raise ValueError("invalid SCAN row")
            record(rows, (name, "".join(site.split())), numbers[:3], experiment)
    if rows.keys() != set(SITES):
        raise ValueError("missing SCAN sites")
    return rows


def cc_table(path, experiment):
    """Read only the CORE65 part of benchmark, not the CCSDT small-molecule rows."""
    if xps.core.sha(path) != CC_SHA:
        raise ValueError("changed CCSD* workbook")
    with ZipFile(path) as z:
        strings = [
            "".join(s.itertext())
            for s in ElementTree.fromstring(z.read("xl/sharedStrings.xml"))
        ]
        sheet = ElementTree.fromstring(z.read("xl/worksheets/sheet2.xml"))
    rows = {}
    headers = {}
    for row in sheet.findall(".//{*}row"):
        i = int(row.attrib["r"])
        if not 35 <= i <= 101:
            continue
        cells = {}
        for cell in row.findall("{*}c"):
            column = cell.attrib["r"].rstrip("0123456789")
            if column in ("A", "B", "C", "E"):
                value = cell.findtext("{*}v")
                cells[column] = strings[int(value)] if cell.get("t") == "s" else value
        if i <= 36:
            headers[i] = cells
        elif cells["A"] in FORMULAS:
            label = "".join(cells["B"].split())
            key = (FORMULAS[cells["A"]], label[0] + "1s" + label[1:])
            record(rows, key, [cells["C"], cells["E"]], experiment)
    if (
        not headers[35]["A"].endswith("CORE65 compilation")
        or headers[36] != {"A": "molecule", "B": "label", "C": "Exp", "E": CC}
        or rows.keys() != set(SITES)
    ):
        raise ValueError("incomplete CORE65 table or wrong method")
    return rows


def external(primary, scan, cc):
    if xps.core.sha(scan) != SCAN_SHA:
        raise ValueError("changed SCAN supplement")
    experiment = {key: line[0] for key, line in xps.references(primary).items()}
    text = subprocess.check_output(["pdftotext", "-layout", str(scan), "-"], text=True)
    tables = [
        scan_table(text, 1, "QZVP", experiment),
        scan_table(text, 2, "TZVP", experiment),
        cc_table(cc, experiment),
    ]
    columns = np.array([np.concatenate([t[k] for t in tables]) for k in SITES])
    return experiment, dict(zip((*SCAN_COLUMNS, CC), columns.T, strict=True))


def prediction(data, expected, items, experiment):
    if (
        (data["xc"], data["grid"]) != expected
        or data["source_sha256"] != xps.sources()
        or data["coordinates_sha256"] != xps.core.GEOMETRY_SHA256
        or data["HARTREE_EV"] != xps.core.constants.HARTREE_EV
    ):
        raise ValueError("wrong functional, grid, solver source, geometry or units")
    if data["failures"]:
        return None
    if data["table_sha256"] != xps.core.TABLE_SHA256:
        raise ValueError("wrong experimental source")
    molecules = data["molecules"]
    xps.validate(molecules, items)
    values = []
    for name, site in SITES:
        row = molecules[name]["lines"][site]
        if row["experiment_eV"] != experiment[name, site]:
            raise ValueError("experiment mismatch in atomx run")
        values.append(row["binding_eV"])
    if not np.isfinite(values).all():
        raise ValueError("nonfinite atomx prediction")
    return np.array(values)


def metrics(error):
    """Take differences of signed errors before taking any absolute values."""
    if np.shape(error) != (len(SITES),) or not np.isfinite(error).all():
        raise ValueError("need 16 finite signed errors")
    error = np.asarray(error)
    lines = dict(zip(SITES, error, strict=True))
    pair = [lines[n, a] - lines[n, b] for n, (a, b) in xps.PAIRS.items()]
    per_molecule = [
        np.mean([abs(lines[n, k]) for k in group]) for n, group in xps.SITES.items()
    ]
    return dict(
        mae_eV=np.mean(abs(error)),
        molecule_mae_eV=np.mean(per_molecule),
        max_abs_eV=np.max(abs(error)),
        pair_mae_eV=np.mean(np.abs(pair)),
    )


def evaluate(experiment, columns, predictions):
    if (
        set(columns) != {*SCAN_COLUMNS, CC}
        or predictions.keys() != RUNS.keys()
        or set(experiment) != set(SITES)
    ):
        raise ValueError("incomplete benchmark")
    labels = np.array([experiment[k] for k in SITES])
    errors = {}
    for name, values in (columns | predictions).items():
        if values is None and name in RUNS:
            continue
        if np.shape(values) != labels.shape:
            raise ValueError("incomplete spectrum")
        errors[name] = values - labels
    scores = {k: metrics(err) for k, err in errors.items()}
    comparison = {}
    for name in RUNS:
        if name not in scores:
            continue
        comparison[name] = {}
        for ref in columns:
            better = {k: bool(v < scores[ref][k]) for k, v in scores[name].items()}
            count = int(np.count_nonzero(abs(errors[name]) < abs(errors[ref])))
            comparison[name][ref] = dict(lines_better=count, lower=better)
    change = worst_site = None
    if {"scan4", "scan3"} <= errors.keys():
        shifts = abs(predictions["scan4"] - predictions["scan3"])
        change = np.max(shifts)
        worst_site = SITES[int(np.argmax(shifts))]
    grid_pass = bool(change is not None and change <= 0.01)
    passed = (
        grid_pass
        and "xps" in scores
        and all(all(comparison["scan4"][ref]["lower"].values()) for ref in SCAN_COLUMNS)
    )
    return dict(
        lines=len(SITES),
        molecules=len(xps.SITES),
        pairs=len(xps.PAIRS),
        metrics=scores,
        comparison=comparison,
        max_grid_change_eV=change,
        max_grid_change_site=worst_site,
        grid_pass=grid_pass,
        scan4_leads_all_four_SCAN_columns=passed,
    )


def report(geometry, primary, scan, cc, runs):
    items = xps.inputs(geometry)
    experiment, columns = external(primary, scan, cc)
    predictions, failures, hashes = {}, {}, {}
    versions = set()
    for name, expected in RUNS.items():
        path = runs / (name + ".json")
        hashes[name] = xps.core.sha(path)
        data = json.loads(path.read_bytes())
        versions.add(data["pyscf"])
        predictions[name] = prediction(data, expected, items, experiment)
        if data["failures"]:
            failures[name] = data["failures"]
    if len(versions) != 1:
        raise ValueError("mixed PySCF versions")
    return dict(
        script_sha256=xps.core.sha(__file__),
        input_sha256=hashes,
        geometry_sha256=xps.core.GEOMETRY_SHA256,
        primary_sha256=xps.core.TABLE_SHA256,
        scan_sha256=SCAN_SHA,
        cc_sha256=CC_SHA,
        pyscf=versions.pop(),
        methods=RUNS,
        reference_dois=dict(
            primary="10.1021/acs.jpclett.9b03423.s001",
            scan="10.1063/5.0134459",
            cc="10.1021/acs.jctc.6c00015.s001",
        ),
        failures=failures,
        **evaluate(experiment, columns, predictions),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("coordinates", "primary", "scan", "cc", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--runs", type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args()
    result = report(args.coordinates, args.primary, args.scan, args.cc, args.runs)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        result["metrics"],
        result["grid_pass"],
        result["scan4_leads_all_four_SCAN_columns"],
    )
