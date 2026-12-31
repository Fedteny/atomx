"""Measure only a missing, low-shell two-electron insertion on the frozen CI."""

import argparse
import json
import os
import resource
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from atomx.constants import HARTREE_EV
from atomx.methods import pair_screened as vp
from atomx.numerics.bspline import evaluate
from docs.gw_p0 import ar, ar_freq

pr = ar.pr
pair = pr.pair
OLD = ar.HERE / "ar.json"
HERE = Path(__file__).resolve().parent


def sources():
    files = [
        OLD,
        Path(__file__).resolve(),
        *(
            Path(m.__file__).resolve()
            for m in (vp, vp.da, vp.basis, vp.knots, vp.breit_ci, evaluate, ar_freq)
        ),
    ]
    return ar.sources() | {
        str(p.relative_to(ar.xes.ROOT)): ar.xes.digest(p) for p in files
    }


def project(angular, spin, ws, states, hydro, blocks):
    """Matched Furry spinors, no orthogonalization or overlap rescaling."""
    # Integrate on the union of both knot partitions over their common box.
    # Both compact-support expansions are zero outside their own box.
    knots = np.unique(np.concatenate([ws["t"], hydro["t"]]))
    knots = knots[knots <= min(ws["t"][-1], hydro["t"][-1])]
    x, gw = np.polynomial.legendre.leggauss(max(ws["ks"], hydro["ks"]))
    step = np.diff(knots) * 0.5
    gr = (knots[:-1, None] + step[:, None] * (1 + x)).ravel()
    w = np.outer(step, gw).ravel()
    overlaps = {}
    for key, t in states.items():
        psi = np.array(
            [
                evaluate.eval_P(t.spinor[0], hydro, gr),
                evaluate.eval_Q(t.spinor[1], hydro, gr),
            ]
        )
        raw = np.array(
            [
                [evaluate.eval_P(p, ws, gr), evaluate.eval_Q(q, ws, gr)]
                for p, q in spin[key[1]]
            ]
        )
        overlaps[key] = np.einsum("bcr,cr,r->b", raw, psi, w)
    delta = []
    bounds = []
    for j, channel in enumerate(angular):
        cols = []
        inc = []
        for n in (2, 3) if j else (1,):
            block = blocks[n]
            used = {orb for pair_label in block.labels for orb in pair_label}
            labels, v = ar_freq._embed(
                channel, j, {k: b for k, b in overlaps.items() if k in used}
            )
            idx = [labels.index(x) for x in block.labels]
            x = v[:, idx]
            cols.append(x)
            inc.append(x @ block.photon @ x.T)
        b = np.column_stack(cols)
        bounds.append(np.linalg.eigvalsh(b.T @ b).tolist())
        delta.append(sum(inc))
    return delta, bounds


def run(z):
    loads = [os.getloadavg()[0]]
    cpu = process_time()
    start = perf_counter()
    data = json.loads(OLD.read_bytes())
    if data["sources"] != ar.sources():
        raise ValueError("CI source drift")
    base = next(r for r in data["cases"] if r["mesh"] == [z, 5, 14])
    r = ar.parent(z)
    f = pair.gw.reference(r, lmax=5)
    ws = f.cache.bsp_data
    stamp = sha256(repr(f.keys).encode())
    for values in (f.spinors, f.energies, ws["tp"]):
        stamp.update(values.tobytes())
    if stamp.hexdigest() != base["spinors"]:
        raise ValueError("CI orbitals changed")
    grid = ws["gr"]
    potential = pair.gw.projected_poles.SampledNuclearPotential(
        grid, np.array([r._nuclear_potential(v) for v in grid.flat]).reshape(grid.shape)
    )
    spin = {}
    h = {}
    for k in dict.fromkeys(key[1] for key in f.keys):
        spin[k], h[k] = pair._contract(f, potential, k, 14)
    channels, ham = zip(*(pr._electric(f, spin, h, j) for j in (0, 1)), strict=True)
    nms = {
        k: pr.recoil.recoil_radial_matrix([(p, q, k) for p, q in x], ws, z)
        for k, x in spin.items()
    }
    se = pr._radiative(f, spin, "shabaev")
    for j, m in enumerate(ham):
        m += pr._magnetic(f, spin, channels[j], j, len(m))
        m += (
            pr._one_body(nms, channels[j], j, len(m))
            + pr._sms(f, spin, channels[j], j, len(m))
        ) / base["mass_me"]
        m += pr._one_body(se, channels[j], j, len(m))
    primary = np.concatenate(
        [np.repeat((np.arange(14) == 0) & (a == -1), 14) for a, _ in channels[1]]
    )

    def stage():
        out = pr._state(
            f, spin, channels, ham, 2 * np.linalg.eigvalsh(h[-1])[0] - 1.0, primary
        )
        out["split"] = np.diff(out["omega"])[::2]
        return {k: np.asarray(v).tolist() for k, v in out.items()}

    before = stage()
    for t, value in before.items():
        np.testing.assert_allclose(value, base["stages"]["qed"][t], rtol=0, atol=1e-9)
    t0 = perf_counter()
    states, hydro = vp._bound(z, 140, with_wk=False)
    blocks = vp._blocks(z, states, hydro, 20, 64)
    delta, bounds = project(channels, spin, ws, states, hydro, blocks)
    for x, y in zip(ham, delta, strict=True):
        x += y
    after = stage()
    f.cache.release_shared_banks()
    wall = perf_counter() - start
    delta = {
        k: ((np.asarray(after[k]) - before[k]) * HARTREE_EV * 1000).tolist()
        for k in ("ground", "upper", "omega", "split")
    }
    loads.append(os.getloadavg()[0])
    return dict(
        z=z,
        spinors=stamp.hexdigest(),
        projected_norms=bounds,
        before=before,
        after=after,
        photon_ha={str(n): b.photon.tolist() for n, b in blocks.items()},
        delta_meV=delta,
        seconds=wall,
        extra_s=perf_counter() - t0,
        cpu_s=process_time() - cpu,
        loads=loads,
        affinity=sorted(os.sched_getaffinity(0)),
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("z", type=int, choices=[18, 22, 26])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    src = sources()
    record = run(args.z)
    if src != sources():
        raise RuntimeError("source drift")
    print(args.z, record["seconds"], record["delta_meV"], flush=True)
    args.out.write_text(
        json.dumps(dict(sources=src, result=record), allow_nan=False) + "\n"
    )
