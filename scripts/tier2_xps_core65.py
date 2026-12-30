"""Frozen gas-phase 1s ΔSCF subset of the original CORE65 benchmark."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from atomx import constants
from atomx.providers import pyscf_adapter as adapter

GEOMETRY_SHA256 = "6a3c1b39cb30dab0cd4160df2978fa4faa8e5225fc89c8e02c42f8025489add9"
TABLE_SHA256 = "510c19ce1ea75876e16251875b0f325da39d382dc70aa2da47de24a965ccec7a"
# Table S1 (experimental column), DOI 10.1021/acs.jpclett.9b03423.s001.
# All <=18-electron molecules having a unique site per heavy element.
# Methylamine has only a nitrogen reference in Table S1.
REFERENCES = {
    "methane": {"C": 290.84},
    "carbon monoxide": {"O": 542.10, "C": 296.23},
    "fluoromethane": {"F": 692.40, "C": 293.56},
    "methanol": {"O": 538.88, "C": 292.30},
    "formaldehyde": {"O": 539.33, "C": 294.38},
    "water": {"O": 539.70},
    "ammonia": {"N": 405.52},
    "hydrogen cyanide": {"N": 406.80, "C": 293.50},
    "methylamine": {"N": 405.17},
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def geometries(path):
    """Validate SI 002 bytes and select molecules by chemistry, before scoring."""
    if sha(path) != GEOMETRY_SHA256:
        raise ValueError("changed CORE65 geometry attachment")
    blocks = path.read_text().strip().split("\n\n")
    if len(blocks) != 32:
        raise ValueError("expected the 32 CORE65 geometries")
    selected = {}
    for block in blocks:
        count, label, *lines = block.splitlines()
        cas, name = label.removeprefix("# CAS ").split(", ", 1)
        name = name.strip()
        atoms = [line.split()[0] for line in lines]
        heavy = [symbol for symbol in atoms if symbol != "H"]
        charges = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9}
        n = sum(charges[s] for s in atoms)
        if int(count) != len(atoms):
            raise ValueError(f"bad atom count: {name}")
        if n <= 18 and len(set(heavy)) == len(heavy) and n % 2 == 0:
            if name in selected or set(REFERENCES[name]) - set(heavy):
                raise ValueError(f"ambiguous core identity: {name}")
            selected[name] = (cas, ";".join(lines), n)
    if set(selected) != set(REFERENCES):
        raise ValueError("missing frozen core sites")
    return selected


def make_scf(xyz, basis, charge):
    from pyscf import dft, gto

    mol = gto.M(
        atom=xyz,
        unit="Angstrom",
        basis=basis,
        nucmod="gauss",
        charge=charge,
        spin=charge,
        max_memory=2000,
        verbose=0,
    )
    if not np.all(mol._atm[:, gto.NUC_MOD_OF] == gto.NUC_GAUSS) or mol.has_ecp():
        raise ValueError("expected all-electron Gaussian nuclei")
    mf = (dft.ROKS if charge else dft.RKS)(mol, xc="PBE0").sfx2c1e()
    mf.grids.level = 3
    mf.small_rho_cutoff = 0.0
    mf.conv_tol = 1e-10
    mf.conv_tol_grad = 1e-7
    mf.max_cycle = 100
    mf.chkfile = None
    return mf


def verify(mf, n):
    """Rebuild the gradient using the final density, outside the DIIS loop."""
    c, occ, s = mf.mo_coeff, mf.mo_occ, mf.get_ovlp()
    dm = mf.make_rdm1()
    if dm.ndim == 3:
        dm = dm.sum(axis=0)
    orth = float(np.max(abs(c.T @ s @ c - np.eye(len(occ)))))
    count = float(np.trace(dm @ s))
    grad = float(np.linalg.norm(mf.get_grad(c, occ)))
    expected = [2] * (n // 2) + [1] * (n % 2)
    if (
        not mf.converged
        or mf.mol.nelectron != n
        or not np.array_equal(np.sort(occ)[::-1][: len(expected)], expected)
        or not abs(count - n) <= 1e-7
        or not orth <= 1e-7
        or not grad <= 1e-5
    ):
        raise ArithmeticError(f"SCF gate: N={count}, orth={orth}, grad={grad}")
    return dict(
        n_electrons=n,
        trace_DS=count,
        energy_Ha=float(mf.e_tot),
        occupation=occ[occ != 0].tolist(),
        gradient_Ha=grad,
        orthogonality=orth,
        cycles=mf.cycles,
        nao=mf.mol.nao,
    )


def core_index(ground, element):
    """Resolve 1s only among occupied states and verify its site projection."""
    occupied = np.flatnonzero(ground.mo_occ == 2)
    space = SimpleNamespace(
        mo_coeff=ground.mo_coeff[:, occupied],
        mol=ground.mol,
        get_ovlp=ground.get_ovlp,
    )
    position, label = adapter._resolve_core_orbital_index(space, element + " 1s")
    idx = int(occupied[position])
    sites = [i for i in range(ground.mol.natm) if ground.mol.atom_symbol(i) == element]
    if len(sites) != 1:
        raise ValueError("expected a unique site")
    _, _, lo, hi = ground.mol.aoslice_by_atom()[sites[0]]
    s = ground.get_ovlp()
    covector = s[lo:hi] @ ground.mo_coeff[:, idx]
    projection = float(covector @ np.linalg.solve(s[lo:hi, lo:hi], covector))
    if ground.mo_energy[idx] > -5 or not 0.9 <= projection <= 1 + 1e-7:
        raise ValueError("expected a site-localized doubly occupied 1s orbital")
    return idx, label, projection


def hole(ground, xyz, basis, element):
    idx, label, projection = core_index(ground, element)
    s = ground.get_ovlp()
    ref = ground.mo_coeff[:, idx]
    mf = make_scf(xyz, basis, 1)
    np.testing.assert_array_equal(s, mf.get_ovlp())
    np.testing.assert_allclose(mf.get_hcore(), ground.get_hcore(), atol=1e-10, rtol=0)
    n = ground.mol.nelectron - 1

    def mom(mo_energy, mo_coeff):
        return adapter._mom_core_hole_occ(mo_coeff, mo_energy, s, ref, n, 1)

    mf.get_occ = lambda mo_energy, mo_coeff: mom(mo_energy, mo_coeff)[0]
    initial_occ, _, _ = mom(ground.mo_energy, ground.mo_coeff)
    frozen = mf.make_rdm1(ground.mo_coeff, initial_occ)
    frozen_energy = float(mf.energy_tot(dm=frozen))
    mf.kernel(dm0=frozen)
    result = verify(mf, n)
    final_occ, final_idx, overlap = mom(mf.mo_energy, mf.mo_coeff)
    if not np.array_equal(final_occ, mf.mo_occ) or not overlap >= 0.9:
        raise ArithmeticError(f"{label} hole identity lost")
    return dict(
        **result,
        label=label,
        site_projection=projection,
        initial_index=idx,
        final_index=final_idx,
        overlap=overlap,
        frozen_energy_Ha=frozen_energy,
    )


def binding(ground, final):
    if ground["n_electrons"] != final["n_electrons"] + 1:
        raise ValueError("expected removal of one electron")
    value = (final["energy_Ha"] - ground["energy_Ha"]) * constants.HARTREE_EV
    if not np.isfinite(value) or value <= 0:
        raise ValueError("invalid binding energy")
    return value


def score(data):
    expected = {(name, el) for name, sites in REFERENCES.items() for el in sites}
    found = {(name, el) for name, rec in data.items() for el in rec["holes"]}
    if found != expected:
        raise ValueError("incomplete CORE65 subset")
    errors = []
    for name, el in sorted(expected):
        record = data[name]["holes"][el]
        error = record["binding_eV"] - REFERENCES[name][el]
        record.update(experiment_eV=REFERENCES[name][el], signed_error_eV=error)
        errors.append(error)
    maximum = float(np.max(np.abs(errors)))
    return dict(
        lines=len(errors),
        mae_eV=float(np.mean(np.abs(errors))),
        max_abs_eV=maximum,
        passed=maximum <= 0.22,
    )


def run(geometry):
    import pyscf

    pyscf.lib.num_threads(1)
    inputs = geometries(geometry)
    molecules = {}
    for name, (cas, xyz, n) in inputs.items():
        for basis in ["def2-tzvp", "def2-svp"] if n == 10 else ["def2-tzvp"]:
            print(name, basis, flush=True)
            ground = make_scf(xyz, basis, 0)
            ground.kernel()
            initial = verify(ground, n)
            holes = {}
            for el in REFERENCES[name]:
                final = hole(ground, xyz, basis, el)
                final["binding_eV"] = binding(initial, final)
                final["relaxation_eV"] = (
                    final["energy_Ha"] - final["frozen_energy_Ha"]
                ) * constants.HARTREE_EV
                holes[el] = final
            result = dict(cas=cas, basis=basis, initial=initial, holes=holes)
            if basis == "def2-tzvp":
                molecules[name] = result
            else:
                molecules[name]["basis_control"] = result
                result["delta_TZ_minus_SV_eV"] = (
                    molecules[name]["holes"][el]["binding_eV"] - holes[el]["binding_eV"]
                )
    return dict(
        source_sha256={
            Path(p).name: sha(p)
            for p in (__file__, constants.__file__, adapter.__file__)
        },
        coordinates_sha256=GEOMETRY_SHA256,
        table_sha256=TABLE_SHA256,
        benchmark_doi="10.1021/acs.jpclett.9b03423",
        pyscf=pyscf.__version__,
        HARTREE_EV=constants.HARTREE_EV,
        model="Gaussian nuclei sfX2C-1e PBE0 RKS/ROKS MOM grid 3",
        molecules=molecules,
        score=score(molecules),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path, help="ACS SI 002 coordinates")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run(args.geometry)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["score"])
