"""Controlled finite-frequency current correction in a low DHF shell subspace."""

import argparse
import json
import resource
from itertools import combinations_with_replacement
from pathlib import Path
from time import perf_counter

import numpy as np

from atomx.angular.clebsch import clebsch_gordan
from atomx.physics.csf import breit_ci, matrix, transverse
from docs.gw_p0 import ar

pr = ar.pr
pair = pr.pair


def _coupled(a, b, j):
    ja, jb = (2 * abs(t[1]) - 1 for t in (a, b))
    mmax = min(ja, jb)
    for m in range(-mmax, mmax + 1, 2):
        yield (*a, m), (*b, -m), clebsch_gordan(ja, m, jb, -m, 2 * j, 0)


def coupled_element(a, b, c, d, j, radial):
    """Both creation orders of a normalized pair, projected from M=0."""
    value = 0.0
    for ma, mb, x in _coupled(a, b, j):
        for mc, md, y in _coupled(c, d, j):
            labels = ma, mb, mc, md
            for r, s, sign in ((2, 3, 1), (3, 2, -1)):
                for key, w in breit_ci.breit_terms(0, 1, r, s, sign * x * y, labels):
                    value += w * radial(key)
    return value / np.sqrt((1 + (a == b)) * (1 + (c == d)))


def _basis(f, spin, nmax):
    """Occupied + lowest positive virtuals through nmax, in radial order."""
    states = {}
    overlaps = {}
    energies = {}
    ws = f.cache.bsp_data
    weights = np.tile(ws["grw"].ravel(), 2)
    for k, columns in spin.items():
        l = pair.rpa.l_of_kappa(k)
        ids = [i for i, (_, kk) in enumerate(f.keys) if kk == k]
        y = pair._values(columns, ws).reshape(len(columns), -1)
        for n, t in zip(range(l + 1, nmax + 1), ids, strict=False):
            if f.energies[t] >= 0:
                raise ArithmeticError("unbound projected orbital")
            states[n, k] = tuple(f.spinors[t])
            energies[n, k] = f.energies[t]
            x = pair._values([states[n, k]], ws).reshape(-1)
            overlaps[n, k] = y @ (x * weights)
    return states, energies, overlaps


def _embed(channels, j, overlaps):
    """Overlap of each contracted basis pair with the retained low pairs."""
    n = len(overlaps[1, -1])
    labels = []
    vectors = []
    m = n**2 if j else n * (n + 1) // 2
    row, col = np.triu_indices(n)
    for i, (a, b) in enumerate(channels):
        for r, x in overlaps.items():
            for s, y in overlaps.items():
                if r[1] != a or s[1] != b or (a == b and r > s):
                    continue
                block = np.zeros((len(channels), m))
                t = np.outer(x, y)
                if j:
                    block[i] = t.ravel()
                else:
                    block[i] = (t[row, col] + t[col, row]) / np.sqrt(
                        (1 + (r == s)) * (1.0 + (row == col))
                    )
                labels.append((r, s))
                vectors.append(block.ravel())
    return labels, np.stack(vectors, axis=1)


def correction(f, spin, channels, nmax):
    states, energies, o = _basis(f, spin, nmax)
    ws = f.cache.bsp_data
    finite = transverse.radial_evaluator(states, ws, energies)
    zero = transverse.radial_evaluator(states, ws, dict.fromkeys(states, 0.0))
    static = matrix._breit_radial_evaluator(states, ws, f.nuclear_charge, ws["ns"])
    delta = []
    check = 0.0
    details = []
    for j, block in enumerate(channels):
        labels, v = _embed(block, j, o)
        t = np.zeros((len(labels), len(labels)))
        for i, k in combinations_with_replacement(range(len(labels)), 2):
            args = (*labels[i], *labels[k], j)
            z = coupled_element(*args, zero)
            check = max(check, abs(z - coupled_element(*args, static)))
            t[i, k] = t[k, i] = coupled_element(*args, finite) - z
        details.append(
            dict(
                labels=labels,
                increment=t.tolist(),
                min_projection=float(np.linalg.eigvalsh(v.T @ v)[0]),
            )
        )
        delta.append(v @ t @ v.T)
    if check >= 1e-8:
        raise ArithmeticError("zero-frequency mismatch")
    return delta, details, check


def run(path):
    source = ar.sources() | {
        str(p.relative_to(ar.xes.ROOT)): ar.xes.digest(p)
        for p in [
            Path(__file__).resolve(),
            *(Path(m.__file__).resolve() for m in (transverse, breit_ci, matrix)),
        ]
    }
    t = perf_counter()
    r = ar.parent(18)
    f = pair.gw.reference(r, lmax=5)
    ws = f.cache.bsp_data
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
        k: pr.recoil.recoil_radial_matrix([(p, q, k) for p, q in x], ws, 18)
        for k, x in spin.items()
    }
    se = pr._radiative(f, spin, "shabaev")
    mass = 40 * ar.CODATA["2022"]["_amu"] / ar.CODATA["2022"]["_me"] - 18
    for j, m in enumerate(ham):
        m += pr._magnetic(f, spin, channels[j], j, len(m))
        m += (
            pr._one_body(nms, channels[j], j, len(m))
            + pr._sms(f, spin, channels[j], j, len(m))
        ) / mass
        m += pr._one_body(se, channels[j], j, len(m))
    primary = np.concatenate(
        [np.repeat((np.arange(14) == 0) & (a == -1), 14) for a, _ in channels[1]]
    )

    def evaluate(blocks):
        stage = pr._state(
            f, spin, channels, blocks, 2 * np.linalg.eigvalsh(h[-1])[0] - 1.0, primary
        )
        return {k: np.asarray(v).tolist() for k, v in stage.items()}

    base = evaluate(ham)
    trials = []
    for nmax in (2, 3):
        delta, details, zero_error = correction(f, spin, channels, nmax)
        st = evaluate([m + d for m, d in zip(ham, delta, strict=True)])
        trials.append(dict(nmax=nmax, zero_error=zero_error, details=details, stage=st))
        print(nmax, zero_error, st["omega"], flush=True)
    f.cache.release_shared_banks()
    data = dict(
        sources=source,
        base=base,
        trials=trials,
        seconds=perf_counter() - t,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    path.write_text(json.dumps(data, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
