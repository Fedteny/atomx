"""Reuse bare D2 Coulomb and exchange on a matched ghost Ce(IV) reference.

The AO and auxiliary spaces and their coordinates coincide. The molecular
one-body Hamiltonian, electron count, density, orbitals and induced-dipole
field do not transfer. Compare against a fresh independent AO JKfit solve.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import (
    ce_batch,
    ce_compensation,
    ce_ground,
    ce_gwfast,
    ce_joint,
    ce_oxygen,
    ce_precision,
    ce_project,
    ce_speed,
    ce_structure,
    ce_tile,
    ce_vertex,
)
from scripts.experimental_sources import ce_efg, ce_mg

BASE = Path(ce_precision.__file__).with_suffix(".json")
BASIS = "def2-tzvp"
# Keep both references in core. The 2.3 GB shared map is already
# resident when the independent ghost rebuilds the AO DF factors.
MAX_MEMORY_MB = 6144
ORDER = ("shared", "direct", "direct", "shared")


def identity():
    source = ce_precision.identity()
    source.update(
        baseline="f914803b490520d852a0b61feebd0be9229e9a23",
        ns=120,
        ghost_max_memory_MB=MAX_MEMORY_MB,
        oxygen_basis=BASIS,
        geometry_case="B_dir",
    )
    for p in (
        __file__,
        BASE,
        ce_precision.__file__,
        ce_tile.__file__,
        ce_ground.__file__,
        ce_compensation.__file__,
        ce_batch.__file__,
    ):
        f = Path(p).resolve()
        source["sha256"][str(f.relative_to(BASE.parents[2]))] = ce_structure.sha(f)
    return source


def _same_functions(a, b):
    """Check the actual shell data as well as the molecular and auxiliary metrics."""
    if not (
        a.natm == b.natm == 9
        and a.nbas == b.nbas
        and a.nao == b.nao
        and not a.cart
        and not b.cart
        and a._basis["O"] == b._basis["GHOST-O"]
        and a._basis["Ce"] == b._basis["Ce"]
        and np.array_equal(a.atom_coords(), b.atom_coords())
        and np.array_equal(a.ao_loc_nr(), b.ao_loc_nr())
    ):
        raise ValueError("different ghost AO or auxiliary basis")
    for i in range(a.nbas):
        if (
            a.bas_atom(i) != b.bas_atom(i)
            or a.bas_angular(i) != b.bas_angular(i)
            or not np.array_equal(a.bas_exp(i), b.bas_exp(i))
            or not np.array_equal(a.bas_ctr_coeff(i), b.bas_ctr_coeff(i))
        ):
            raise ValueError("different ghost shell")
    if not np.allclose(
        a.intor_symmetric("int1e_ovlp"),
        b.intor_symmetric("int1e_ovlp"),
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError("different ghost metric")


def _trial(gas, host):
    from pyscf import df, gto

    ce_ground._view(host)
    m = host.mol
    if not (
        m.nelectron == 106
        and gas.mol.nelectron == 26
        and np.array_equal(m.atom_charges(), [30] + [8] * 8)
        and gas.with_df.auxbasis == ce_oxygen.AUX
        and m._ecp == gas.mol._ecp
        and m._basis["Ce"] == gas.mol._basis["Ce"]
    ):
        raise ValueError("require matching Ce and CeO8 endpoints")
    xyz = m.atom_coords()
    ghost = gto.M(
        atom=[("Ce", xyz[0])] + [("ghost-O", r) for r in xyz[1:]],
        basis={"Ce": m._basis["Ce"], "ghost-O": m._basis["O"]},
        ecp=m._ecp,
        charge=4,
        unit="bohr",
        verbose=0,
        max_memory=MAX_MEMORY_MB,
    )
    if not (
        ghost.nelectron == 26
        and np.array_equal(ghost.atom_charges(), [30] + [0] * 8)
        and ghost._ecp == m._ecp
    ):
        raise ValueError("changed Ce core or ghost charge")
    trial = ce_ground._reference(ghost)
    aux = df.addons.make_auxmol(ghost, ce_oxygen.AUX)
    _same_functions(m, ghost)
    _same_functions(host.with_df.auxmol, aux)
    return trial, aux


def solve(gas, host, *, method):
    """Fresh independent initial density and SCF in both arms."""
    if method not in ("shared", "direct"):
        raise ValueError("unknown ghost method")
    start = perf_counter()
    trial, aux = _trial(gas, host)
    dm0 = ce_oxygen._bare(gas, trial)
    if method == "shared":
        frame = copy(host.ce_ground.frame)
        if not isinstance(frame, ce_tile._Frame):
            raise ValueError("require a tiled D2 map")
        # Only reuse the bare scalar operator. Never rebind the host snapshot.
        frame.fields = np.empty((0, frame.fields.shape[1]))
        frame.nocc = trial.mol.nelectron // 2
        trial.with_df.auxmol = aux
        trial.with_df._cderi = host.ce_ground.factors
        trial.get_veff = lambda mol, dm, *args, **kwargs: frame.scalar(dm)
    trial.kernel(dm0=dm0)
    if method == "shared":
        del trial.get_veff
    if not trial.converged:
        raise ArithmeticError("unconverged ghost")
    audit = ce_joint._audit(trial, ce_oxygen.AUX)
    if audit["gradient_Ha"] >= trial.conv_tol_grad:
        raise ArithmeticError("ghost residual exceeds SCF target")
    audit["wall_s"] = perf_counter() - start
    return trial, audit


def _endpoint(gas, host, atom, method):
    t = perf_counter()
    trial, audit = solve(gas, host, method=method)
    # The projection requires the same full AO J,K three times. Limit
    # reuse to this single stationary snapshot and reject changed density.
    density = trial.make_rdm1()
    j, k = trial.get_jk(dm=density)
    fock = trial.get_hcore() + j - 0.5 * k
    view = trial.copy()
    view.get_fock = lambda: fock

    def jk(*, dm):
        if not np.array_equal(dm, density):
            raise ValueError("changed ghost density")
        return j, k

    view.get_jk = jk
    correction, _, _, report, _ = ce_oxygen._field(gas, view)
    active, field, orbs, bsp, diag = atom
    h = np.diag(diag) + ce_project.lift(field - correction, orbs, bsp)
    bands = ce_vertex._bands(host, active, orbs, bsp, h)
    entry = dict(
        method=method,
        reference=audit,
        ghost=report,
        bands=bands,
        wall_s=perf_counter() - t,
    )
    return entry, (trial.make_rdm1(), trial.get_hcore(), correction)


def _differences(x, y):
    return {
        k: float(np.max(abs(np.subtract(x[k], y[k]))))
        for k in ("bands_cm1", "oscillator_strength")
    }


def compare(row, ref, arrays, base):
    x, y = row["reference"], ref["reference"]
    for k in ("basis_sha256", "cycles", "electrons", "nao", "naux"):
        if x[k] != y[k]:
            raise ArithmeticError(f"changed ghost state or SCF history: {k}")
    errors = _differences(row["bands"], ref["bands"])
    errors["energy_Ha"] = abs(x["energy_Ha"] - y["energy_Ha"])
    for k, a, b in zip(("dm", "hcore", "operator_Ha"), arrays, base, strict=True):
        if a.shape != b.shape:
            raise ArithmeticError("changed operator shape")
        errors[k] = float(np.max(abs(a - b)))
    if not all(v < (1e-6 if k == "bands_cm1" else 1e-10) for k, v in errors.items()):
        raise ArithmeticError(f"ghost mismatch {errors}")
    return errors


def run(db):
    source = identity()
    if len(source["affinity"]) != 2 or set(source["threads"].values()) != {"1"}:
        raise RuntimeError("pin two cores with single-threaded math libraries")
    old = json.loads(BASE.read_bytes())
    start, cpu = perf_counter(), os.times()
    load = [os.getloadavg()[0]]
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        task = pool.submit(ce_gwfast.solve, 120)
        gas, host, bath, ground = ce_tile.solve(oxygen_basis=BASIS)
        _, active, field, projection, dress = ce_ground.project(gas, host)
        orbs, bsp, diag, ion = task.result()
    ce_speed.check_ion(ion, old["ion"])
    atom = active, field, orbs, bsp, diag
    joined = perf_counter() - start
    print("prepared", joined, flush=True)
    h = np.diag(diag) + ce_project.lift(field, orbs, bsp)
    original = ce_vertex._bands(host, active, orbs, bsp, h)
    rows = []
    for method in ORDER:
        row, arrays = _endpoint(gas, host, atom, method)
        if not rows:
            base = arrays
            obs = ce_vertex.score(ion, db)
            studies = {"paterek": ce_efg.read(db), "zapadlik": ce_mg.read(db)}
            scores = ce_precision.score(row["bands"]["bands_cm1"], obs, studies)
            first = perf_counter() - start
        row["difference"] = compare(row, rows[0] if rows else row, arrays, base)
        rows.append(row)
        load.append(os.getloadavg()[0])
        print(method, row["wall_s"], row["difference"], flush=True)
    previous = old["results"][BASIS]
    delta = {}
    for key, current in (("original", original), ("counterpoise", rows[0]["bands"])):
        delta[key] = _differences(current, previous["bands"][key])
    for key, a, b in (
        ("host", ground["cluster"], previous["references"]["polarized"]),
        ("ghost", rows[0]["reference"], previous["ghost"]["reference"]),
    ):
        if a["basis_sha256"] != b["basis_sha256"]:
            raise ValueError("changed baseline basis")
        delta[key + "_Ha"] = a["energy_Ha"] - b["energy_Ha"]
    if identity() != source:
        raise ArithmeticError("source changed")
    return dict(
        source=source,
        ground=ground,
        projection=projection,
        hybridization=dress,
        ion=ion,
        original=original,
        rows=rows,
        scores=scores,
        previous_difference=delta,
        joined_s=joined,
        first_complete_s=first,
        wall_s=perf_counter() - start,
        cpu_with_children_s=sum(os.times()[:4]) - sum(cpu[:4]),
        load=load,
        load_ok=max(load) < 16,
        parent_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        child_peak_rss_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )


if __name__ == "__main__":
    import sys

    ce_structure.dump(sys.argv[2], run(sys.argv[1]))
