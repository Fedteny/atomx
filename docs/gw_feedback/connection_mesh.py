"""Integrate the scalar Si independent-particle optical trace with local PW subspaces.

Use diamond symmetry and exact Cartesian nonlocal projectors at each micro-point.
No empirical interpolation corrections. This diagnostic does not interpolate W.
"""

import argparse
import json
import os
import resource
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import linalg as la
from scipy.integrate import trapezoid

from atomx.methods.finite_q import BlochBlock
from docs.gw_p0 import si_fresh, si_projector
from docs.non_xas import optics

EV = optics.bo.EV_PER_HA
HERE = Path(__file__).resolve().parent
REF = HERE.parent / "gw_p0/si.json"
CASES = {7: (1, 2, 3, 6), 14: (1, 2, 3)}
CUTS = (40, 80, 120)


def sources():
    paths = [
        Path(m.__file__)
        for m in (si_fresh, si_projector, si_fresh.q_si, optics, optics.bo)
    ]
    return {
        str(p.relative_to(HERE.parents[1])): optics.digest(p)
        for p in [*paths, Path(__file__), REF, optics.ARCHIVE]
    }


def stencil(r):
    """Nearest integer representatives modulo r, averaged over all ties."""
    if type(r) is not int or not 1 <= r <= 6:
        raise ValueError("unsupported refinement")
    x = np.indices((4 * r + 1,) * 3).reshape(3, -1).T - 2 * r
    # Gram of the primitive reciprocal vectors, in cubic units.
    norm = 4 * np.sum(x * x, axis=1) - x.sum(axis=1) ** 2
    cell = np.ravel_multi_index((x % r).T, (r,) * 3)
    best = np.full(r**3, int(norm.max()))
    np.minimum.at(best, cell, norm)
    # The smallest eigenvalue of the primitive Gram is 1.
    if best.max() >= (2 * r + 1) ** 2:
        raise ArithmeticError("incomplete nearest-point enumeration")
    hit = norm == best[cell]
    counts = np.bincount(cell[hit])
    if not counts.all():
        raise ArithmeticError("missing cell")
    return x[hit] / r, 1 / (r**3 * counts[cell[hit]])


def offsets(ratios):
    """Reuse each distinct micro-point only once at a given coarse center."""
    common = int(np.lcm.reduce(ratios))
    by_shift = {}
    for r in ratios:
        x, weights = stencil(r)
        for dx, w in zip(x, weights, strict=True):
            key = tuple(np.rint(dx * common).astype(int))
            by_shift.setdefault(key, []).append((r, w))
    return [(np.array(t) / common, v) for t, v in by_shift.items()]


@dataclass(frozen=True)
class Cell:
    b: np.ndarray
    block: BlochBlock
    potential: si_projector.Silicon
    p: np.ndarray
    h0: np.ndarray

    def shifted(self, x):
        """Bloch Hamiltonian in one fixed PW eigenspace and its velocity."""
        y, dy = self.potential.overlaps(self.block, self.b, x, derivative=True)
        d = np.tile(self.potential.strength, 2)
        y = y.reshape(len(y), -1)
        dy = dy.reshape(len(y), -1, 3)
        eye = np.eye(len(y))
        h = (
            self.h0
            + x @ x * 0.5 * eye
            + np.einsum("iab,i->ab", self.p, x)
            + y.conj() @ (d[:, None] * y.T)
        )
        t = y.conj() @ (d[:, None] * dy.reshape(len(y), -1, 3).transpose(2, 1, 0))
        velocity = self.p + x[:, None, None] * eye + t + t.conj().swapaxes(-2, -1)
        return h, velocity


def cell(out, i, energy, b, kb):
    """Keep all eigenspaces below the frozen 120 eV source cutoff."""
    w = optics.bo.read_wavefunc(out / f"wfk{i + 1}_pw.dat")
    g, cart = optics.bo.signed_g(w["gidx"], (48,) * 3, w["rec"], w["tpiba"])
    c = w["bands"][energy < 120]
    ks = energy[energy < 120] / EV
    k = w["k"] @ np.linalg.inv(w["rec"])
    block = BlochBlock(k, ks, g, c[:, None, :])
    p = np.stack([(c.conj() * u) @ c.T for u in (cart + w["k"] * w["tpiba"]).T])
    y = kb.overlaps(block, b, np.zeros(3)).reshape(len(c), -1)
    h0 = np.diag(ks) - y.conj() @ (np.tile(kb.strength, 2)[:, None] * y.T)
    return Cell(b, block, kb, p, h0)


def transition(a, x):
    h, v = a.shifted(x)
    energy, u = la.eigh(h, driver="evd")
    if energy[4] <= energy[3] or energy[-1] * EV <= 80:
        raise ArithmeticError("gap closed or incomplete 80 eV window")
    vel = u[:, 4:].conj().T @ (v @ u[:, :4])
    de = energy[4:, None] - energy[None, :4]
    s = np.mean(abs(vel) ** 2, axis=0) / de**2
    return energy, de, s


def run(folder, n):
    load = os.getloadavg()[0]
    t0 = time.perf_counter()
    cpu = time.process_time()
    b, _, loader, source = si_fresh.dataset(folder, n)
    del loader
    if not np.allclose(
        b, b[0, 1] * (np.ones((3, 3)) - 2 * np.eye(3)), atol=1e-11, rtol=0
    ):
        raise ValueError("unsupported reciprocal basis")
    ref = next(z for z in json.loads(REF.read_bytes())["optical"] if z["mesh"] == n)
    if source != ref["source"]:
        raise ValueError("input drift")
    vol = (2 * np.pi) ** 3 / abs(np.linalg.det(b))
    out = folder / "OUT.ABACUS"
    kb = si_projector.read(folder / "Si.UPF")
    e, occ = optics.bo.read_eig_occ(out / "eig_occ.txt")
    e -= e[:, :4].max()
    with np.load(optics.ARCHIVE, allow_pickle=False) as data:
        nk, w = data["nk"], data["omega"]
    x = optics.coordinates(nk)
    obs = (nk[:, 1] + 1j * nk[:, 2]) ** 2
    window = trapezoid(x * obs.imag, x)
    # Only interpolation endpoints needed to reproduce all 46 samples.
    right = np.searchsorted(w, x)
    if right.min() < 1 or right.max() >= len(w):
        raise ValueError("measurement outside optical grid")
    w = w[np.unique(np.r_[right - 1, right])]
    pts = offsets(CASES[n])
    bins = {
        (r, cut): [np.zeros(len(w), complex), 0.0, np.inf, -np.inf]
        for r in CASES[n]
        for cut in CUTS
    }
    t1 = time.perf_counter()
    for i, en in enumerate(e):
        a = cell(out, i, en, b, kb)
        for dx, targets in pts:
            band, de, s = transition(a, dx @ b / n)
            for cut in CUTS:
                # 120 denotes the whole projected space. Smaller windows use
                # final-state energies relative to the unshifted source VBM.
                mask = (
                    band[4:] * EV < cut if cut < 120 else np.ones(len(band) - 4, bool)
                )
                gaps = de[mask].ravel()
                weights = s[mask].ravel() * occ[i, 0]
                y = optics.paired(gaps, weights, w, vol) - 1
                moment = 2 * np.dot(gaps, weights)
                for r, factor in targets:
                    store = bins[r, cut]
                    store[0] += factor * y
                    store[1] += factor * moment
                    store[2] = min(store[2], band[4])
                    store[3] = max(store[3], band[3])
    report = []
    for (r, cut), (chi, moment, cbm, vbm) in bins.items():
        if cbm <= vbm:
            raise ArithmeticError("indirect gap closed")
        eps = 1 + np.interp(x, w, chi)
        row = dict(
            grid=n * r,
            cut=cut,
            window_ratio=trapezoid(x * eps.imag, x) / window,
            score=optics.score(eps, obs),
            peak_eV=x[eps.imag.argmax()] * EV,
            real=eps.real.tolist(),
            imag=eps.imag.tolist(),
            moment=moment,
            indirect_gap_eV=(cbm - vbm) * EV,
        )
        if r == 1:
            old = next(
                v
                for v in ref["results"]
                if v["operator"] == "kb" and v["cut_eV"] == cut
            )
            for field in ("real", "imag", "window_ratio"):
                np.testing.assert_allclose(row[field], old[field], atol=1e-8, rtol=0)
            np.testing.assert_allclose(
                moment / 8, old["ratio_to_local"], atol=1e-10, rtol=0
            )
        report.append(row)
    return dict(
        n=n,
        centers=len(e),
        micro_points=len(pts),
        source=source,
        rows=report,
        input_seconds=t1 - t0,
        wall=time.perf_counter() - t0,
        cpu=time.process_time() - cpu,
        loads=[load, os.getloadavg()[0]],
        rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        affinity=sorted(os.sched_getaffinity(0)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--mesh", type=int, choices=CASES)
    args = p.parse_args()
    src = sources()
    if args.mesh is None and args.root is None:
        cases = {}
        for n in CASES:
            record = json.loads((args.path / f"kp{n}.json").read_bytes())
            if record["sources"] != src or record["case"]["n"] != n:
                raise ValueError("source drift")
            cases[str(n)] = record["case"]
        packed = {"sources": src, "cases": cases}
        file = args.path / "connection_mesh.json"
    elif args.mesh is not None and args.root is not None:
        z = run(args.root / f"s{args.mesh}", args.mesh)
        if src != sources():
            raise RuntimeError("source drift")
        packed = {"sources": src, "case": z}
        file = args.path / f"kp{args.mesh}.json"
    else:
        p.error("pass both --mesh and --root or neither")
    file.write_text(json.dumps(packed, allow_nan=False) + "\n")
