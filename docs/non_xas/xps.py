"""Site-resolved out-of-sample CORE65 test. No target energies enter the solver."""

import argparse
import json
import multiprocessing as mp
import os
import re
import resource
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import tier2_xps_basis as basis
from scripts import tier2_xps_core65 as core

# Zero-based atom indices in SI 002. Every equivalent site is computed.
SITES = {
    "ethane": {"C1s": [0, 1]},
    "ethene": {"C1s": [0, 1]},
    "ethyne": {"C1s": [0, 1]},
    "nitrogen": {"N1s": [0, 1]},
    "carbon dioxide": {"O1s": [0, 2], "C1s": [1]},
    "dimethyl ether": {"O1s": [0], "C1s": [1, 2]},
    "formic acid": {"O1s(OH)": [3], "O1s(C=O)": [0], "C1s": [2]},
    "ozone": {"O1smiddle": [0], "O1sterminal": [1, 2]},
    "acetonitrile": {"N1s": [1], "C1s(CH3)": [2], "C1s(CN)": [0]},
}
PAIRS = {
    "carbon dioxide": ("C1s", "O1s"),
    "acetonitrile": ("C1s(CH3)", "C1s(CN)"),
    "formic acid": ("O1s(OH)", "O1s(C=O)"),
    "ozone": ("O1smiddle", "O1sterminal"),
}


def inputs(path):
    previous = core.geometries(path)
    selected = {}
    for block in path.read_text().strip().split("\n\n"):
        count, label, *rows = block.splitlines()
        cas, name = label.removeprefix("# CAS ").split(", ", 1)
        name = name.strip()
        symbols = [r.split()[0] for r in rows]
        n = sum({"H": 1, "C": 6, "N": 7, "O": 8, "F": 9}[s] for s in symbols)
        if n > 26 or name in previous or name == "oxygen":
            continue
        groups = SITES[name]
        heavy = [i for i, s in enumerate(symbols) if s != "H"]
        if (
            int(count) != len(rows)
            or n % 2
            or name in selected
            or sorted(sum(groups.values(), [])) != heavy
            or any(symbols[i] != k[0] for k, sites in groups.items() for i in sites)
        ):
            raise ValueError(f"wrong atom assignment: {name}")
        selected[name] = (name, cas, ";".join(rows), n)
    if selected.keys() != SITES.keys():
        raise ValueError("incomplete site set")
    return selected


def projection(c, s, lo, hi):
    """C^T S A (A^T S A)^-1 A^T S C with A the site's AO selector."""
    u = s[lo:hi] @ c
    return u.T @ np.linalg.solve(s[lo:hi, lo:hi], u)


def localize(c, s, lo, hi):
    if c.ndim != 2 or c.shape[1] < 2 or not 0 <= lo < hi <= len(s):
        raise ValueError("need multiple occupied 1s orbitals and a valid site")
    roots, vectors = np.linalg.eigh(projection(c, s, lo, hi))
    gap = float(roots[-1] - roots[-2])
    if not (0.9 <= roots[-1] <= 1 + 1e-7 and gap >= 0.5):
        raise ValueError("ambiguous site projector")
    ref = c @ vectors[:, -1]
    if not abs(ref @ s @ ref - 1) < 1e-7:
        raise ArithmeticError("invalid core norm")
    return ref, float(roots[-1]), gap


def scf(xyz, shells, charge, xc="PBE0", grid=3):
    mf = core.make_scf(xyz, shells, charge)
    if xc not in ("PBE0", "SCAN") or grid not in (3, 4):
        raise ValueError("invalid XC or integration grid")
    mf.xc = xc
    mf.grids.level = grid
    mf.max_memory = mf.mol.max_memory = 900
    if mf.mol.nao > 147:
        raise MemoryError("unexpected orbital budget")
    return mf


def hole(ground, xyz, shells, site):
    s = ground.get_ovlp()
    idx = np.flatnonzero((ground.mo_occ == 2) & (ground.mo_energy < -5))
    if len(idx) != sum(z > 1 for z in ground.mol.atom_charges()):
        raise ValueError("incomplete 1s subspace")
    _, _, lo, hi = ground.mol.aoslice_by_atom()[site]
    ref, weight, gap = localize(ground.mo_coeff[:, idx], s, lo, hi)
    mf = scf(xyz, shells, 1, ground.xc, ground.grids.level)
    np.testing.assert_array_equal(s, mf.get_ovlp())
    np.testing.assert_allclose(mf.get_hcore(), ground.get_hcore(), atol=1e-10, rtol=0)
    n = ground.mol.nelectron - 1

    def mom(e, c):
        return core.adapter._mom_core_hole_occ(c, e, s, ref, n, 1)

    mf.get_occ = lambda mo_energy, mo_coeff: mom(mo_energy, mo_coeff)[0]
    # Rotate only the doubly occupied core. Subtract the targeted rank-one
    # beta density exactly, independent of the remaining occupied gauge.
    one = np.asarray(ground.make_rdm1()) / 2
    frozen = np.stack([one, one - np.outer(ref, ref)])
    np.testing.assert_allclose(
        np.trace(frozen @ s, axis1=1, axis2=2),
        [(n + 1) // 2, n // 2],
        rtol=0,
        atol=1e-7,
    )
    frozen_energy = float(mf.energy_tot(dm=frozen))
    mf.kernel(dm0=frozen)
    result = core.verify(mf, n)
    occ, orbital, overlap = mom(mf.mo_energy, mf.mo_coeff)
    final = float(projection(mf.mo_coeff[:, orbital], s, lo, hi))
    if not (
        np.array_equal(occ, mf.mo_occ) and overlap >= 0.9 and 0.9 <= final <= 1 + 1e-7
    ):
        raise ArithmeticError("lost local hole")
    return dict(
        **result,
        atom_index=site,
        core_dim=len(idx),
        initial_weight=weight,
        gap=gap,
        final_index=orbital,
        overlap=overlap,
        final_weight=final,
        frozen_energy_Ha=frozen_energy,
    )


def molecule(item, xc, grid):
    import pyscf

    pyscf.lib.num_threads(1)
    name, cas, xyz, n = item
    print(name, flush=True)
    shells = basis.uncontract_heavy_s(xyz)
    ground = scf(xyz, shells, 0, xc, grid)
    ground.kernel()
    initial = core.verify(ground, n)
    lines = {}
    for key, sites in SITES[name].items():
        holes = []
        for site in sites:
            print(name, key, site, flush=True)
            result = hole(ground, xyz, shells, site)
            result["binding_eV"] = core.binding(initial, result)
            holes.append(result)
        energies = [v["binding_eV"] for v in holes]
        lines[key] = dict(
            holes=holes,
            binding_eV=float(np.mean(energies)),
            spread_eV=float(np.ptp(energies)),
        )
    return dict(cas=cas, initial=initial, lines=lines)


def sources():
    return {
        Path(f).name: core.sha(f)
        for f in (
            __file__,
            core.__file__,
            basis.__file__,
            core.constants.__file__,
            core.adapter.__file__,
        )
    }


def predict(geometry, xc="PBE0", grid=3):
    from pyscf import __version__

    identity = sources()
    items = inputs(geometry)
    start = time.monotonic()
    loads = [os.getloadavg()[0]]
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn")) as pool:
        futures = {
            name: pool.submit(molecule, items[name], xc, grid)
            for name in (
                "dimethyl ether",
                "acetonitrile",
                "formic acid",
                "ozone",
                "carbon dioxide",
                "ethane",
                "ethene",
                "ethyne",
                "nitrogen",
            )
        }
        records = {}
        failures = {}
        for name in items:
            try:
                records[name] = futures[name].result()
            except (ArithmeticError, ValueError, RuntimeError) as err:
                failures[name] = str(err)
    loads.append(os.getloadavg()[0])
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    peak = children.ru_maxrss / 1024
    parent = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(
        "wall_s",
        time.monotonic() - start,
        "worker_cpu_s",
        children.ru_utime + children.ru_stime,
        "peak_MiB",
        peak,
        parent,
        "load",
        loads,
        flush=True,
    )
    if 2 * peak + parent > 3072:
        raise MemoryError("3 GiB work budget exceeded")
    if sources() != identity:
        raise ValueError("changed solver source")
    return dict(
        source_sha256=identity,
        xc=xc,
        grid=grid,
        molecules=records,
        failures=failures,
        pyscf=__version__,
        coordinates_sha256=core.sha(geometry),
        HARTREE_EV=core.constants.HARTREE_EV,
    )


METHODS = ("atomx", "PBE0_dSCF", "evGW0_PBE", "G0W0_PBEh_045")


def parse(text):
    """Match the printed core-site descriptors. Never match by peak energy."""
    head = "Table S1: Core-level binding energies"
    if text.count(head) != 1 or "Table S2:" not in text:
        raise ValueError("missing table S1 boundary")
    rows = text.split(head)[1].split("Table S2:", 1)[0].replace("−", "-")
    result = {}
    for line in rows.splitlines():
        line = line.strip()
        for name in SITES:
            if not line.startswith(name + " "):
                continue
            # The formula may contain spaces. The first 1s label starts
            # the site field, ending immediately before the first BE.
            match = re.search(r"\s([CNO]1s.*?)\s+(?=\d+\.\d+\s)", line)
            if match is None:
                raise ValueError("unrecognized site")
            key = "".join(match[1].split())
            if key not in SITES[name] or (name, key) in result:
                raise ValueError("unexpected or duplicate S1 site")
            *numbers, reference = line[match.end() :].split(maxsplit=7)
            if len(numbers) != 7 or not re.fullmatch(r"\d+(?: \([\d,]+\))?", reference):
                raise ValueError("unexpected table columns")
            data = np.array(numbers, dtype=float)
            be, delta, exp = data[0:6:2], data[1:6:2], data[6]
            if not np.isfinite(data).all() or not (be > 0).all() or not exp > 0:
                raise ValueError("nonphysical S1 energies")
            np.testing.assert_allclose(be - exp, delta, rtol=0, atol=0.011)
            result[name, key] = float(exp), reference, be, delta
    if result.keys() != {(name, k) for name in SITES for k in SITES[name]}:
        raise ValueError("incomplete table S1")
    return result


def references(pdf):
    if core.sha(pdf) != core.TABLE_SHA256:
        raise ValueError("changed original PDF")
    return parse(
        subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"], text=True)
    )


def validate_state(mf, count, nao):
    if not (
        mf["n_electrons"] == count
        and mf["nao"] == nao
        and abs(mf["trace_DS"] - count) <= 1e-7
        and 0 <= mf["gradient_Ha"] <= 1e-5
        and 0 <= mf["orthogonality"] <= 1e-7
        and sorted(mf["occupation"], reverse=True)
        == [2] * (count // 2) + [1] * (count % 2)
    ):
        raise ArithmeticError("invalid state")


def validate(records, items):
    if records.keys() != SITES.keys():
        raise ValueError("missing target molecules")
    for name, rec in records.items():
        _, cas, _, n = items[name]
        if rec["cas"] != cas or rec["lines"].keys() != SITES[name].keys():
            raise ValueError("molecule/site mismatch")
        initial = rec["initial"]

        validate_state(initial, n, initial["nao"])
        for k, row in rec["lines"].items():
            hs = row["holes"]
            if [h["atom_index"] for h in hs] != SITES[name][k]:
                raise ValueError("missing or mislabeled site")
            for h in hs:
                validate_state(h, n - 1, initial["nao"])
                if not (
                    h["gap"] >= 0.5
                    and h["core_dim"] == sum(map(len, SITES[name].values()))
                    and all(
                        0.9 <= h[field] <= 1 + 1e-7
                        for field in ("overlap", "initial_weight", "final_weight")
                    )
                ):
                    raise ArithmeticError("invalid hole")
                np.testing.assert_allclose(
                    core.binding(initial, h), h["binding_eV"], rtol=0, atol=1e-9
                )
            values = [h["binding_eV"] for h in hs]
            np.testing.assert_allclose(
                [np.mean(values), np.ptp(values)],
                [row["binding_eV"], row["spread_eV"]],
                rtol=0,
                atol=1e-9,
            )
            if np.ptp(values) > 0.01:
                raise ArithmeticError("equivalent sites disagree")


def summarize(errors, names):
    names = np.asarray(names)
    output = {}
    for i, method in enumerate(METHODS):
        e = abs(errors[:, i])
        output[method] = dict(
            mae_eV=float(np.mean(e)),
            max_abs_eV=float(np.max(e)),
            molecule_mae_eV=float(
                np.mean([np.mean(e[names == name]) for name in sorted(set(names))])
            ),
            lines_lower_than_atomx=int((e < abs(errors[:, 0])).sum()),
            lines_higher_than_atomx=int((e > abs(errors[:, 0])).sum()),
        )
    return output


def score(records, table):
    expected = {(name, key) for name, lines in SITES.items() for key in lines}
    found = {(name, key) for name, rec in records.items() for key in rec["lines"]}
    if found != expected or table.keys() != expected:
        raise ValueError("incomplete comparison")
    errors = {}
    rounded = []
    for name, rec in records.items():
        for key, line in rec["lines"].items():
            exp, ref, external, delta = table[name, key]
            line.update(
                experiment_eV=exp, reference=ref, error_eV=line["binding_eV"] - exp
            )
            errors[name, key] = np.r_[line["error_eV"], external - exp]
            rounded.append(np.r_[line["error_eV"], delta])
    methods = summarize(np.array(list(errors.values())), [name for name, key in errors])
    shifts = {name: errors[name, a] - errors[name, b] for name, (a, b) in PAIRS.items()}
    return dict(
        molecules=len(records),
        lines=len(errors),
        methods=methods,
        shifts={
            name: dict(
                pair=PAIRS[name],
                experiment_eV=table[name, a][0] - table[name, b][0],
                atomx_eV=records[name]["lines"][a]["binding_eV"]
                - records[name]["lines"][b]["binding_eV"],
            )
            for name, (a, b) in PAIRS.items()
        },
        shift_summary=summarize(np.array(list(shifts.values())), list(shifts)),
        printed_delta_mae_eV=dict(
            zip(METHODS, np.abs(rounded).mean(axis=0).tolist(), strict=True)
        ),
        lower_mae_both=all(
            methods["atomx"][field] < methods[method][field]
            for method in METHODS[1:]
            for field in ("mae_eV", "molecule_mae_eV")
        ),
        accuracy_pass=methods["atomx"]["max_abs_eV"] <= 0.22,
    )


def report(prediction, geometry, pdf):
    if prediction["failures"]:
        raise ArithmeticError(prediction["failures"])
    if (
        prediction["coordinates_sha256"] != core.sha(geometry)
        or prediction["HARTREE_EV"] != core.constants.HARTREE_EV
        or prediction["source_sha256"] != sources()
    ):
        raise ValueError("wrong units, source or coordinates")
    records = prediction["molecules"]
    validate(records, inputs(geometry))
    table = references(pdf)
    return dict(
        **prediction,
        benchmark_doi="10.1021/acs.jpclett.9b03423",
        model=f"Gaussian nuclei sfX2C-1e {prediction['xc']} RKS/ROKS MOM grid {prediction['grid']}, heavy-s decontracted def2-TZVP",
        table_sha256=core.TABLE_SHA256,
        score=score(records, table),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--xc", choices=("PBE0", "SCAN"), default="PBE0")
    parser.add_argument("--grid", choices=(3, 4), type=int, default=3)
    args = parser.parse_args()
    if core.sha(args.pdf) != core.TABLE_SHA256:
        raise ValueError("changed original PDF")
    result = predict(args.geometry, args.xc, args.grid)
    if result["failures"]:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        raise ArithmeticError(result["failures"])
    complete = report(result, args.geometry, args.pdf)
    args.output.write_text(json.dumps(complete, indent=2, allow_nan=False) + "\n")
    print(complete["score"])
