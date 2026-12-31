"""Release only the spin restriction on the final ion in the CORE65 calculation."""

import argparse
import json
import multiprocessing as mp
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from docs.non_xas import scan, xps

HERE = Path(__file__).resolve().parent


def occupations(energies, coeff, s, ref, n):
    """Track the absent beta 1s orbital and retain all other core electrons."""
    overlaps = np.abs(ref @ s @ coeff[1])
    hole = int(np.argmax(overlaps))
    occ = np.zeros_like(energies, dtype=float)
    top = n // 2
    occ[0, np.argsort(energies[0])[:top]] = 1
    lowest = np.argsort(energies[1])[:top]
    if hole not in lowest or energies[1, hole] >= -5:
        raise ArithmeticError("lost beta core")
    occ[1, lowest] = 1
    occ[1, hole] = 0
    return occ, hole, float(overlaps[hole])


def hole(g, xyz, shells, site):
    s = g.get_ovlp()
    core = np.flatnonzero((g.mo_occ == 2) & (g.mo_energy < -5))
    if len(core) != sum(g.mol.atom_charges() > 1):
        raise ValueError("wrong occupied core space")
    _, _, lo, hi = g.mol.aoslice_by_atom()[site]
    ref, p, gap = xps.localize(g.mo_coeff[:, core], s, lo, hi)
    u = xps.scf(xyz, shells, 1, "SCAN", 3).to_uks()
    if u.xc != "SCAN" or u.grids.level != 3 or u.mol.spin != 1:
        raise ValueError("changed model")
    np.testing.assert_allclose(u.get_ovlp(), s, rtol=0, atol=1e-12)
    np.testing.assert_allclose(u.get_hcore(), g.get_hcore(), rtol=0, atol=1e-10)
    n = g.mol.nelectron
    u.get_occ = lambda mo_energy, mo_coeff: occupations(mo_energy, mo_coeff, s, ref, n)[
        0
    ]
    one = g.make_rdm1() / 2
    frozen = np.stack((one, one - np.outer(ref, ref)))
    e0 = float(u.energy_tot(dm=frozen))
    u.kernel(dm0=frozen)
    occ, orb, overlap = occupations(u.mo_energy, u.mo_coeff, s, ref, n)
    c = u.mo_coeff
    proj = float(xps.projection(c[1, :, orb], s, lo, hi))
    grad = float(np.linalg.norm(u.get_grad(c, occ)))
    count = np.trace(u.make_rdm1() @ s, axis1=1, axis2=2)
    orth = float(np.max(abs(c.transpose(0, 2, 1) @ s @ c - np.eye(len(s)))))
    s2 = float(u.spin_square()[0])
    if not (
        u.converged
        and np.array_equal(occ, u.mo_occ)
        and np.max(abs(count - [n // 2, n // 2 - 1])) <= 1e-7
        and grad <= 1e-5
        and orth <= 1e-7
        and 0.9 <= overlap <= 1 + 1e-7
        and 0.9 <= proj <= 1 + 1e-7
        and np.isfinite(s2)
        and s2 >= 0.75 - 1e-7
    ):
        raise ArithmeticError(
            f"failed UKS state at {site}: {grad} {count} {orth} {overlap} {proj} {s2}"
        )
    return dict(
        atom_index=site,
        n_electrons=n - 1,
        energy_Ha=float(u.e_tot),
        frozen_energy_Ha=e0,
        final_index=orb,
        trace_DS=count.tolist(),
        s2=s2,
        gradient_Ha=grad,
        orthogonality=orth,
        initial_weight=p,
        gap=gap,
        overlap=overlap,
        final_weight=proj,
        cycles=u.cycles,
    )


def molecule(item):
    import pyscf

    pyscf.lib.num_threads(1)
    name, cas, xyz, n = item
    shells = xps.basis.uncontract_heavy_s(xyz)
    g = xps.scf(xyz, shells, 0, "SCAN", 3)
    g.kernel()
    initial = xps.core.verify(g, n)
    lines = {}
    for k, sites in xps.SITES[name].items():
        hs = []
        for i in sites:
            h = hole(g, xyz, shells, i)
            h["binding_eV"] = xps.core.binding(initial, h)
            hs.append(h)
            print(name, i, h["binding_eV"], h["s2"], flush=True)
        vals = [h["binding_eV"] for h in hs]
        if np.ptp(vals) > 0.01:
            raise ArithmeticError("equivalent sites disagree")
        lines[k] = dict(holes=hs, binding_eV=float(np.mean(vals)))
    return dict(cas=cas, initial=initial, lines=lines)


def score(records, control):
    errors = []
    changes = []
    contamination = []
    for name, key in scan.SITES:
        a = records[name]
        b = control["molecules"][name]
        if (
            a["cas"] != b["cas"]
            or abs(a["initial"]["energy_Ha"] - b["initial"]["energy_Ha"]) > 1e-7
        ):
            raise ValueError("changed molecule or initial state")
        line, other = a["lines"][key], b["lines"][key]
        if [h["atom_index"] for h in line["holes"]] != xps.SITES[name][key]:
            raise ValueError("wrong site")
        for h, prev in zip(line["holes"], other["holes"], strict=True):
            if (
                h["atom_index"] != prev["atom_index"]
                or abs(h["frozen_energy_Ha"] - prev["frozen_energy_Ha"]) > 1e-7
            ):
                raise ValueError("different frozen states")
            contamination.append(abs(h["s2"] - 0.75))
            np.testing.assert_allclose(
                h["binding_eV"], xps.core.binding(a["initial"], h), rtol=0, atol=1e-9
            )
        vals = [h["binding_eV"] for h in line["holes"]]
        np.testing.assert_allclose(line["binding_eV"], np.mean(vals), rtol=0, atol=1e-9)
        errors.append(line["binding_eV"] - other["experiment_eV"])
        changes.append(line["binding_eV"] - other["binding_eV"])
    metrics = scan.metrics(errors)
    return dict(
        metrics=metrics,
        spin_pass=max(contamination) <= 0.05,
        max_s2_excess=max(contamination),
        min_change_eV=min(changes),
        max_change_eV=max(changes),
        hypothesis=bool(
            max(changes) < 0
            and all(
                metrics[k] < control["score"]["methods"]["atomx"][k]
                for k in ("mae_eV", "molecule_mae_eV")
            )
        ),
    )


def run(path):
    import pyscf

    start = time.monotonic()
    items = xps.inputs(path)
    ctl = HERE / "scan3.json"
    control = json.loads(ctl.read_bytes())
    if (control["xc"], control["grid"], control["pyscf"], control["source_sha256"]) != (
        "SCAN",
        3,
        pyscf.__version__,
        xps.sources(),
    ):
        raise ValueError("unexpected control")
    results = {"nitrogen": molecule(items["nitrogen"])}
    failures = {}
    with ProcessPoolExecutor(6, mp_context=mp.get_context("spawn")) as pool:
        jobs = {
            k: pool.submit(molecule, v)
            for k, v in sorted(items.items(), key=lambda p: -p[1][-1])
            if k != "nitrogen"
        }
        for key, j in jobs.items():
            try:
                results[key] = j.result()
            except (ArithmeticError, ValueError, RuntimeError) as e:
                failures[key] = str(e)
    peak = (
        resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 6
        + resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    )
    print("wall_s", time.monotonic() - start, "peak_bound_KiB", peak, flush=True)
    if peak > 9 * 1024**2:
        raise MemoryError("exceeded 9 GiB")
    return dict(
        solver_sha256=xps.core.sha(__file__),
        control_sha256=xps.core.sha(ctl),
        geometry_sha256=xps.core.sha(path),
        pyscf=pyscf.__version__,
        failures=failures,
        molecules=results,
        score=score(results, control) if not failures else None,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("coordinates", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    data = run(args.coordinates)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(data["score"], data["failures"])
