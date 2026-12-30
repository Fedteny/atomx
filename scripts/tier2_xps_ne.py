"""Neutral Ne gas-phase K binding energy from two matched native DF solves."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from atomx import Atom, Basis, constants
from atomx.methods.dirac_fock import DiracFock
from atomx.types import NuclearModel

REFERENCE_EV = 870.33  # Rydberg limit, DOI 10.3847/1538-4357/836/2/166


def state(charge, ns, nuclear):
    if charge not in (0, 1):
        raise ValueError("expected neutral or singly charged Ne")
    config = f"1s{2 - charge} 2s2 2p6"
    atom = Atom(
        10,
        config=config,
        charge=charge,
        engine="bspline",
        basis=Basis(ns=ns, ks=11, r_max=75.0),
    )
    result = atom.solve(
        DiracFock(
            nuclear=nuclear,
            nuclear_mass_number=20,
            basis_order=11,
            breit=True,
            qed=True,
            core_hole_stationary=True,
        ),
        tol=1e-9,
        orbital_tolerance=1e-8,
        max_iter=160,
    ).result
    occ = {s.label: float(s.occupation) for s in result.subshells}
    diag = result.solver_diagnostics
    correction = result.correction_application
    ec = result.energy_components
    if (
        not result.converged
        or not result.residual <= 1e-9
        or not diag["undamped_orbital_update_norm"] <= 1e-8
        or diag["_core_hole_rotation_mode"] != "local_stationary_v1"
        or diag["_nuclear_profile"]["model"] != nuclear.value
        or occ != {"1s1/2": 2 - charge, "2s1/2": 2, "2p1/2": 2, "2p3/2": 4}
        or correction.skipped
        or correction.stage != "post_scf"
        or diag["se_method"] != "mohr"
        or diag["_breit_provenance"]["mode"] != "dbsr_hf"
    ):
        raise ArithmeticError(f"incomplete or unconverged Ne state: {config}, {diag}")
    terms = dict(
        DF=correction.base_energy,
        Breit=ec["E_Breit"],
        SE=ec["E_SE"],
        VP=ec["E_VP"],
    )
    if not abs(sum(terms.values()) - result.total_energy) < 1e-10:
        raise ArithmeticError("incomplete energy ledger")
    return dict(
        config=config,
        charge=charge,
        occupation=occ,
        nucleus=diag["_nuclear_profile"],
        ns=ns,
        iterations=result.iterations,
        residual=result.residual,
        undamped_update=diag["undamped_orbital_update_norm"],
        max_same_kappa_overlap=ec["max_same_kappa_overlap"],
        terms_Ha=terms,
        energy_Ha=result.total_energy,
    )


def difference(initial, final):
    if initial["nucleus"] != final["nucleus"] or initial["ns"] != final["ns"]:
        raise ValueError("different radial or nuclear inputs")
    if (initial["charge"], final["charge"]) != (0, 1):
        raise ValueError("expected neutral to 1s vacancy")
    delta = {
        name: constants.HARTREE_EV * (final["terms_Ha"][name] - value)
        for name, value in initial["terms_Ha"].items()
    }
    binding = constants.HARTREE_EV * (final["energy_Ha"] - initial["energy_Ha"])
    if not binding > 0 or not abs(sum(delta.values()) - binding) < 1e-8:
        raise ArithmeticError("invalid binding-energy sign or correction ledger")
    return dict(
        initial=initial,
        final=final,
        terms_eV=delta,
        qed_eV=delta["SE"] + delta["VP"],
        binding_eV=binding,
        signed_error_eV=binding - REFERENCE_EV,
    )


def run():
    rows = {}
    for model in (NuclearModel.FERMI, NuclearModel.POINT):
        for ns in (120, 160):
            label = f"{model.value}_{ns}"
            rows[label] = difference(state(0, ns, model), state(1, ns, model))
            print(label, rows[label]["binding_eV"], flush=True)
    change = {
        model: rows[model + "_160"]["binding_eV"] - rows[model + "_120"]["binding_eV"]
        for model in ("point", "fermi")
    }
    root = Path(__file__).resolve().parents[1]
    files = [
        "scripts/tier2_xps_ne.py",
        "src/atomx/constants.py",
        "src/atomx/atom.py",
        "src/atomx/methods/dirac_fock.py",
        "src/atomx/potentials/nuclear.py",
        "src/atomx/corrections/stack.py",
        "src/atomx/corrections/dbsr_breit.py",
        "src/atomx/corrections/qed.py",
    ]
    return dict(
        reference_eV=REFERENCE_EV,
        doi="10.3847/1538-4357/836/2/166",
        source_sha256={
            p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in files
        },
        model="Ne 1s DF, static average Breit, Mohr SE, Uehling VP post-SCF",
        basis_order=11,
        r_max_bohr=75,
        HARTREE_EV=constants.HARTREE_EV,
        results=rows,
        refined_minus_primary_eV=change,
        fermi_minus_point_eV=rows["fermi_120"]["binding_eV"]
        - rows["point_120"]["binding_eV"],
        radial_pass=bool(np.max(np.abs(list(change.values()))) < 1e-3),
        accuracy_pass=bool(abs(rows["fermi_120"]["signed_error_eV"]) <= 0.22),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run()
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
