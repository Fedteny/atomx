"""Distinguish a core radial basis effect from an experimental XPS score."""

import argparse
import json
from pathlib import Path

from scripts import tier2_xps_core65 as xps


def uncontract_heavy_s(xyz):
    from pyscf import gto

    basis = {}
    for element in sorted({atom.split()[0] for atom in xyz.split(";")}):
        shells = gto.basis.load("def2-tzvp", element)
        if element != "H":
            s = gto.uncontract([shell for shell in shells if shell[0] == 0])
            shells = s + [shell for shell in shells if shell[0] != 0]
        basis[element] = shells
    return basis


def run(geometry, baseline):
    import pyscf

    pyscf.lib.num_threads(1)
    primary = json.loads(baseline.read_text())
    if (
        primary["source_sha256"]["tier2_xps_core65.py"] != xps.sha(xps.__file__)
        or primary["coordinates_sha256"] != xps.sha(geometry)
        or primary["pyscf"] != pyscf.__version__
    ):
        raise ValueError("inconsistent primary calculation")
    records, changes = {}, []
    for name, (cas, xyz, n) in xps.geometries(geometry).items():
        print(name, flush=True)
        ref = primary["molecules"][name]
        basis = uncontract_heavy_s(xyz)
        ground = xps.make_scf(xyz, basis, 0)
        ground.kernel()
        initial = xps.verify(ground, n)
        if ref["cas"] != cas or ref["initial"]["nao"] >= initial["nao"]:
            raise ValueError("incorrect basis-control identity")
        initial["change_eV"] = (
            initial["energy_Ha"] - ref["initial"]["energy_Ha"]
        ) * xps.constants.HARTREE_EV
        holes = {}
        for el in xps.REFERENCES[name]:
            final = xps.hole(ground, xyz, basis, el)
            final["binding_eV"] = xps.binding(initial, final)
            final["change_eV"] = (
                final["energy_Ha"] - ref["holes"][el]["energy_Ha"]
            ) * xps.constants.HARTREE_EV
            change = final["change_eV"] - initial["change_eV"]
            if (
                abs(change - (final["binding_eV"] - ref["holes"][el]["binding_eV"]))
                > 1e-9
            ):
                raise ArithmeticError("inconsistent state-energy differences")
            changes.append(abs(change))
            final["binding_change_eV"] = change
            holes[el] = final
        records[name] = dict(cas=cas, initial=initial, holes=holes)
    return dict(
        script_sha256=xps.sha(__file__),
        baseline_sha256=xps.sha(baseline),
        model="def2-TZVP with all non-H s primitives uncontracted",
        score=xps.score(records),
        molecules=records,
        max_change_eV=max(changes),
        basis_stable=max(changes) <= 0.05,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.geometry, args.baseline)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["score"], result["max_change_eV"])
