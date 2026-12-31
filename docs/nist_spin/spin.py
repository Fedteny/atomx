"""Recompute paired SCAN core holes and decompose each determinant into S sectors."""

import argparse
import json
import multiprocessing as mp
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import eval_jacobi

from atomx.properties import spin_projection
from docs.non_xas import scan, uks, xps

REFERENCE = {"ROKS": "scan3.json", "UKS": "uks.json"}
SHA = xps.core.sha
EV = xps.core.constants.HARTREE_EV


def identities():
    return xps.sources() | {
        Path(p).name: SHA(p)
        for p in (
            __file__,
            spin_projection.__file__,
            uks.__file__,
            scan.__file__,
            *(uks.HERE / value for value in REFERENCE.values()),
        )
    }


def decompose(a, b, s, solver_s2, pure):
    p = spin_projection.project_collinear(a, b, s)
    m = (a.shape[1] - b.shape[1]) / 2
    overlap = a.conj().T @ s @ b
    direct = float(m * (m + 1) + b.shape[1] - np.linalg.norm(overlap) ** 2)
    np.testing.assert_allclose([direct, solver_s2], p.spin_squared, atol=1e-7, rtol=0)
    if pure and p.probabilities[0] < 1 - 1e-11:
        raise ArithmeticError("spin-restricted determinant is contaminated")
    residuals = []
    for angle in (0.0, 0.73, 1.57, 2.31, 3.76):
        c, t = np.cos(angle / 2), np.sin(angle / 2)
        matrix = np.block(
            [
                [c * np.eye(p.n_alpha), -t * overlap],
                [t * overlap.conj().T, c * np.eye(p.n_beta)],
            ]
        )
        d = p.twice_spin[0]
        wigner = c**d * sum(
            w * eval_jacobi(i, 0, d, np.cos(angle))
            for i, w in enumerate(p.probabilities)
        )
        residuals.extend(
            [
                abs(np.linalg.det(matrix) - wigner),
                abs(p.rotation_overlap(angle) - wigner),
            ]
        )
    if not max(residuals) <= 1e-11 or abs(sum(p.probabilities) - 1) > 1e-11:
        raise ArithmeticError("rotation or normalization gate")
    return dict(
        twice_spin=list(p.twice_spin),
        weights=list(p.probabilities),
        principal_cosines=list(p.principal_cosines),
        s2=p.spin_squared,
        solver_s2=float(solver_s2),
        overlap_s2=direct,
        rotation_error=max(residuals),
    )


def ion(g, xyz, shells, ref, lo, hi, frozen, model):
    """Reuse each original occupation rule and retain the occupied subspaces."""
    n = g.mol.nelectron
    s = g.get_ovlp()
    mf = xps.scf(xyz, shells, 1, "SCAN", 3)
    if model == "UKS":
        mf = mf.to_uks()

        def mom(e, c):
            return uks.occupations(e, c, s, ref, n)
    elif model == "ROKS":

        def mom(e, c):
            return xps.core.adapter._mom_core_hole_occ(c, e, s, ref, n - 1, 1)
    else:
        raise ValueError("unknown final-state model")
    if (mf.xc, mf.grids.level, mf.mol.spin, mf.small_rho_cutoff) != ("SCAN", 3, 1, 0):
        raise ValueError("changed SCF")
    np.testing.assert_allclose(mf.get_ovlp(), s, atol=1e-12, rtol=0)
    np.testing.assert_allclose(mf.get_hcore(), g.get_hcore(), atol=1e-10, rtol=0)
    mf.get_occ = lambda mo_energy, mo_coeff: mom(mo_energy, mo_coeff)[0]
    e0 = float(mf.energy_tot(dm=frozen))
    mf.kernel(dm0=frozen.copy())
    c = mf.mo_coeff
    occ, orb, overlap = mom(mf.mo_energy, c)
    grad = float(np.linalg.norm(mf.get_grad(c, occ)))
    traces = np.trace(mf.make_rdm1() @ s, axis1=1, axis2=2)
    if model == "UKS":
        ca, cb = c
        oa, ob = occ
    else:
        ca = cb = c
        oa, ob = occ > 0, occ == 2
    a, b = ca[:, oa > 0], cb[:, ob > 0]
    orth = max(float(np.max(abs(cc.T @ s @ cc - np.eye(len(s))))) for cc in (ca, cb))
    weight = float(xps.projection(cb[:, orb], s, lo, hi))
    alpha = float(np.linalg.norm(ref @ s @ a) ** 2)
    if not (
        mf.converged
        and np.isfinite(mf.e_tot)
        and np.array_equal(occ, mf.mo_occ)
        and (a.shape[1], b.shape[1]) == (n // 2, n // 2 - 1)
        and not ob[orb]
        and np.max(abs(traces - [n // 2, n // 2 - 1])) <= 1e-7
        and grad <= 1e-5
        and orth <= 1e-7
        and all(0.9 <= v <= 1 + 1e-7 for v in (alpha, weight, overlap))
    ):
        raise ArithmeticError(
            f"{model} failed: {grad} {orth} {alpha} {weight} {overlap} {traces}"
        )
    return dict(
        energy_Ha=float(mf.e_tot),
        frozen_energy_Ha=e0,
        binding_eV=float((mf.e_tot - g.e_tot) * EV),
        cycles=mf.cycles,
        gradient_Ha=grad,
        orthogonality=orth,
        trace_DS=traces.tolist(),
        alpha_occupied=alpha,
        beta_index=int(orb),
        beta_overlap=float(overlap),
        beta_site=weight,
        spin=decompose(a, b, s, mf.spin_square()[0], model == "ROKS"),
    )


def molecule(item):
    import pyscf

    pyscf.lib.num_threads(1)
    name, cas, xyz, n = item
    shells = xps.basis.uncontract_heavy_s(xyz)
    g = xps.scf(xyz, shells, 0, "SCAN", 3)
    g.kernel()
    initial = xps.core.verify(g, n)
    s = g.get_ovlp()
    a = g.mo_coeff[:, g.mo_occ == 2]
    initial["spin"] = decompose(a, a, s, g.spin_square()[0], True)
    core = np.flatnonzero((g.mo_occ == 2) & (g.mo_energy < -5))
    if len(core) != sum(g.mol.atom_charges() > 1):
        raise ValueError("wrong occupied core space")
    one = np.asarray(g.make_rdm1()) / 2
    sites = []
    failures = {}
    for line, indices in xps.SITES[name].items():
        for idx in indices:
            row = dict(line=line, atom_index=idx)
            sites.append(row)
            lo, hi = g.mol.aoslice_by_atom()[idx, 2:]
            ref, weight, gap = xps.localize(g.mo_coeff[:, core], s, lo, hi)
            row.update(core_weight=weight, core_gap=gap)
            frozen = np.stack((one, one - np.outer(ref, ref)))
            for model in REFERENCE:
                print(name, line, idx, model, flush=True)
                try:
                    row[model] = ion(g, xyz, shells, ref, lo, hi, frozen, model)
                except (
                    ValueError,
                    ArithmeticError,
                    RuntimeError,
                    AssertionError,
                ) as exc:
                    failures[f"{idx} {model}"] = str(exc)
    return dict(cas=cas, initial=initial, sites=sites, failures=failures)


def predict(path):
    import pyscf

    items = xps.inputs(path)
    identities_before = identities()
    start = time.monotonic()
    results, failures = {}, {}
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as pool:
        futures = {
            name: pool.submit(molecule, items[name])
            for name in sorted(items, key=lambda k: -items[k][-1])
        }
        for name, f in futures.items():
            try:
                results[name] = f.result()
                if results[name]["failures"]:
                    failures[name] = results[name]["failures"]
            except (ValueError, ArithmeticError, RuntimeError, AssertionError) as exc:
                failures[name] = str(exc)
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    peak = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss + 4 * child.ru_maxrss
    ) / 1024
    print(
        "wall_s",
        time.monotonic() - start,
        "cpu_s",
        child.ru_utime + child.ru_stime,
        "rss_bound_MiB",
        peak,
        flush=True,
    )
    if peak > 8192:
        raise MemoryError("8 GiB exceeded")
    if identities() != identities_before:
        raise ValueError("solver changed during run")
    return dict(
        source_sha256=identities_before,
        pyscf=pyscf.__version__,
        geometry_sha256=SHA(path),
        HARTREE_EV=EV,
        model="Gaussian nuclei sfX2C-1e SCAN grid 3, heavy-s decontracted def2-TZVP",
        molecules=results,
        failures=failures,
    )


def summarize(data):
    if (
        data["failures"]
        or data["geometry_sha256"] != xps.core.GEOMETRY_SHA256
        or data["HARTREE_EV"] != EV
        or data["source_sha256"] != identities()
        or data["molecules"].keys() != xps.SITES.keys()
    ):
        raise ValueError("incomplete trial or identity mismatch")
    old = {
        model: json.loads((uks.HERE / path).read_text())
        for model, path in REFERENCE.items()
    }
    ro = old["ROKS"]
    if (
        ro["source_sha256"] != xps.sources()
        or ro["table_sha256"] != xps.core.TABLE_SHA256
        or old["UKS"]["control_sha256"] != SHA(uks.HERE / "scan3.json")
        or old["UKS"]["solver_sha256"] != SHA(uks.__file__)
        or any(c["failures"] or c["pyscf"] != data["pyscf"] for c in old.values())
    ):
        raise ValueError("changed comparison model")
    errors = {k: [] for k in REFERENCE}
    holes = []
    drift = []
    for name, group in xps.SITES.items():
        rec = data["molecules"][name]
        expected = [(line, i) for line, indices in group.items() for i in indices]
        if (
            rec["failures"]
            or [(r["line"], r["atom_index"]) for r in rec["sites"]] != expected
        ):
            raise ValueError("missing or mislabeled site")
        for line in group:
            selected = [r for r in rec["sites"] if r["line"] == line]
            target = ro["molecules"][name]["lines"][line]["experiment_eV"]
            for model in REFERENCE:
                ref = old[model]["molecules"][name]
                if rec["cas"] != ref["cas"]:
                    raise ValueError("changed molecule")
                drift.append(
                    abs(rec["initial"]["energy_Ha"] - ref["initial"]["energy_Ha"])
                )
                energies = []
                for r, previous in zip(
                    selected, ref["lines"][line]["holes"], strict=True
                ):
                    v = r[model]
                    for key in ("energy_Ha", "frozen_energy_Ha"):
                        drift.append(abs(v[key] - previous[key]))
                    if (
                        previous["atom_index"] != r["atom_index"]
                        or abs(v["spin"]["s2"] - previous.get("s2", 0.75)) > 1e-7
                    ):
                        raise ValueError("changed spin or core site")
                    energies.append((v["energy_Ha"] - rec["initial"]["energy_Ha"]) * EV)
                    np.testing.assert_allclose(
                        v["binding_eV"], energies[-1], atol=1e-9, rtol=0
                    )
                if np.ptp(energies) > 0.01:
                    raise ArithmeticError("equivalent sites disagree")
                errors[model].append(float(np.mean(energies) - target))
            for r in selected:
                a, b = r["ROKS"], r["UKS"]
                drift.append(abs(a["frozen_energy_Ha"] - b["frozen_energy_Ha"]))
                spin = b["spin"]
                w = spin["weights"]
                excess = spin["s2"] - 0.75
                contamination = sum(w[1:])
                holes.append(
                    dict(
                        name=name,
                        line=line,
                        atom_index=r["atom_index"],
                        lowering_eV=a["binding_eV"] - b["binding_eV"],
                        non_doublet=contamination,
                        quartet_share=w[1] / contamination if contamination else None,
                        quartet_only_error=excess / 3 - contamination,
                        spin_pass=excess <= 0.05,
                    )
                )
    if not max(drift) <= 1e-7 or len(holes) != 23:
        raise ArithmeticError("reference drift or missing results")
    failed = [h for h in holes if not h["spin_pass"]]
    return dict(
        experimental_doi=ro["benchmark_doi"],
        table_sha256=ro["table_sha256"],
        maximum_energy_drift_Ha=max(drift),
        metrics={k: scan.metrics(v) for k, v in errors.items()},
        sites=holes,
        failed_spin=len(failed),
        quartet_dominant=bool(failed)
        and all(h["quartet_share"] > 0.95 for h in failed),
        quartet_approximation=all(abs(h["quartet_only_error"]) <= 0.001 for h in holes),
        same_maximum=max(holes, key=lambda h: h["lowering_eV"])
        == max(holes, key=lambda h: h["non_doublet"]),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("geometry", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    record = predict(args.geometry)
    try:
        record["score"] = summarize(record)
    finally:
        args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(record["score"]["metrics"])
