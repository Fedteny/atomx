"""Cross the same free-ion representation into the same polarizable YAG host.

Read the second specimen only at scoring time. Do not replace a computed
energy, mix orbitals between references or calibrate to a measured gap.
"""

import hashlib
import json
import os
import resource
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from atomx.constants import HARTREE_CM1, HARTREE_EV
from atomx.reference_data import spectra
from docs.branch_physics import ce, ce_ion, ce_yag, penetration
from scripts.experimental_sources import ce_n2

PRIMARY = "yag-xu-2007"
SECOND = "yag-assylbayev-2025"


def observations(db):
    """Require registered record identities including source, processing and units."""
    result = {}
    with spectra.connect(db) as con:
        for meta, expected, _ in ce_n2.positions():
            key = meta["id"]
            saved, x, _ = spectra.read(con, key)
            if saved != spectra.describe(meta, expected, None)[0]:
                raise ValueError(f"observation changed: {key}")
            if saved["axis"] == "wavelength" and saved["x_unit"] == "nm":
                result[key] = 1e7 / x[0]
            elif saved["axis"] == "photon_energy" and saved["x_unit"] == "eV":
                result[key] = x[0] * HARTREE_CM1 / HARTREE_EV
            else:
                raise ValueError(f"unsupported units for {key}")
    return result


def _score_pair(bands, obs):
    a = np.asarray(bands[:2])
    if a.shape != (2,) or not 0 < a[0] < a[1] or not np.isfinite(a).all():
        raise ValueError("require the two lowest absorption bands in energy order")
    result = {}
    for scan in (PRIMARY, SECOND):
        b = np.array([obs[f"{scan}-{i}"] for i in (1, 2)])
        result[scan] = dict(
            observed_cm1=b.tolist(),
            relative=(a / b - 1).tolist(),
            error_cm1=(a - b).tolist(),
            spacing_error_cm1=float(np.diff(a - b)[0]),
        )
    return result


def evaluate(db, route, ns, *, diagnose=False):
    """Fresh SCF through two band sets, three gas lines, f and scoring."""
    load = os.getloadavg()[0]
    start, cpu = perf_counter(), process_time()
    if route == "df":
        orbs, bsp, diag, _ = ce.solve(ns)
    elif route == "gw":
        orbs, bsp, diag, _ = ce_ion.solve(ns, 16, 800.0)
    else:
        raise ValueError("expected df or gw")
    t1 = perf_counter()
    h, cross, sigma, alpha, ref = ce_yag.assemble(orbs, bsp, diag)
    models = {
        "o8": ce.yag(orbs, bsp, diag)["with_monopole"],
        "static": ce_yag._bands(orbs, bsp, h, ref),
        "induced": ce_yag._bands(orbs, bsp, h + cross + sigma, ref),
    }
    obs = observations(db)
    lines = {}
    for i, j in ((0, 2), (0, 3), (1, 3)):
        indices = [ce.SPIN.index((*ce.KEYS[a], 1)) for a in (i, j)]
        theory = (diag[indices[1]] - diag[indices[0]]) * HARTREE_CM1
        measured = obs[f"asd-ce-3-{i}-{j}"]
        lines[f"{i}-{j}"] = dict(
            theory_cm1=theory, observed_cm1=measured, relative=theory / measured - 1
        )
    scored = {}
    for name, model in models.items():
        scored[name] = dict(
            bands_cm1=model["bands_cm1"],
            oscillator_strength=model["oscillator_strength"],
            **_score_pair(model["bands_cm1"], obs),
        )
    times = dict(
        route=route,
        ns=ns,
        wall_s=perf_counter() - start,
        cpu_s=process_time() - cpu,
        gas_s=t1 - start,
        process_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        load=[load, os.getloadavg()[0]],
    )
    result = dict(lines=lines, yag=scored)
    if diagnose:
        result["response_sensitivity"] = _probe(orbs, bsp, h, cross, sigma, alpha, ref)
    return result, times


def _probe(orbs, bsp, h, cross, sigma, alpha, ref):
    """Rank and size controls, outside the timed comparison."""
    host = json.loads(Path(ce.__file__).with_name("ce_lines.json").read_text())["yag"]
    cell, sites, charges, cage = ce_yag.host(host)
    moments = alpha * ce_yag._local_field(cell, sites, charges, cage, 0.18, 6.0, 1e-4)
    # O-O distances under periodic boundary conditions.
    oxygen = sites[charges == -2]
    delta = oxygen[:, None, :] - oxygen
    delta -= cell * np.rint(delta / cell)
    dist = np.linalg.norm(delta, axis=-1)
    np.fill_diagonal(dist, np.inf)
    radii = [alpha ** (1 / 3), dist.min() / 2]

    def summarize(mat):
        e, c = np.linalg.eigh(mat)
        np.testing.assert_allclose(mat, mat.conj().T, atol=1e-11, rtol=0)
        np.testing.assert_allclose(e[::2], e[1::2], atol=1e-11, rtol=0)
        d = (abs(c[14:]) ** 2).sum(axis=0)
        if max(d[:14]) >= 0.5 or min(d[14:]) <= 0.5:
            return dict(status="interleaved", d_weights=d[::2].tolist())
        return ce_yag._bands(orbs, bsp, mat, ref)["bands_cm1"]

    ranks = {}
    for rank in (1, 2, 3, 6):
        trial = penetration.project(orbs, bsp, cage, alpha, rank=rank)
        if rank == 1:
            np.testing.assert_allclose(trial, sigma, rtol=0, atol=1e-12)
        ranks[str(rank)] = summarize(h + cross + trial)
    spheres = []
    for a in radii:

        def response(order, step, a=a):
            q = np.repeat([1 / (2 * step), -1 / (2 * step)], len(cage))
            displaced = np.vstack((cage + step * moments, cage - step * moments))
            static = penetration.project(
                orbs, bsp, displaced, q, a=a, potential=True, order=order
            )
            return static + penetration.project(
                orbs, bsp, cage, alpha, a=a, order=order
            )

        m = response(16, 1e-4)
        fine = response(24, 5e-5)
        error = np.linalg.norm(m - fine, ord=2) * HARTREE_CM1
        if not error < 1e-3:
            raise ArithmeticError(f"sphere integration failed: {error}")
        spheres.append(
            dict(radius_bohr=a, operator_delta_cm1=error, bands_cm1=summarize(h + m))
        )
    return dict(partial_field_rank=ranks, uniform_sphere=spheres)


def provenance():
    source = ce_ion._source()
    source["sha256"].update(ce_yag.provenance()["sha256"])
    root = Path(__file__).resolve().parents[2]
    for path in (
        Path(__file__),
        Path(penetration.__file__),
        Path(ce_n2.__file__),
        Path(spectra.__file__),
        ce_n2.ROOT / "yag_transfer.json",
        root / "data/experimental_spectra/catalog.json",
        root / "data/experimental_spectra/points.npz",
    ):
        source["sha256"][str(path.resolve().relative_to(root))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    return source


def run(db):
    source = provenance()
    results, timing = {}, []
    for ns, schedule in [
        (50, ("df", "gw", "df", "gw", "gw", "df")),
        (80, ("gw", "df")),
    ]:
        for i, route in enumerate(schedule):
            key = f"{route}-{ns}"
            first = key not in results
            row, stats = evaluate(db, route, ns, diagnose=first)
            stats["phase"] = ("initial" if i < 2 else "warm") if ns == 50 else "refine"
            timing.append(stats)
            print(stats, flush=True)
            if first:
                results[key] = row
            elif any(results[key][k] != v for k, v in row.items()):
                raise ArithmeticError("non-reproducible matched run")
    if source != provenance():
        raise RuntimeError("inputs changed during comparison")
    return dict(
        source=source,
        results=results,
        timings=timing,
        load_ok=max(max(t["load"]) for t in timing) < 16,
    )


if __name__ == "__main__":
    import sys

    report = run(sys.argv[1])
    with Path(sys.argv[2]).open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
