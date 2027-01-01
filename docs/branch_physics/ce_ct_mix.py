"""Real nonorthogonal state interaction in the Ce(IV) neutral singlet space.

The ground polarization is already in h. Relative to it, Q measures the
change of whitened bath source. A common field optimized for the equal
ensemble gives H = H_frozen - q.Q + (q.q/2)S in the excited space. This is
a linear Hermitian problem, distinct from separate nonlinear optimizations
of each state. Neither root is used to tune the field. Energies in Hartree.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import resource
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import eigh

from atomx.constants import HARTREE_CM1, HARTREE_EV
from docs.branch_physics import ce_bath, ce_bright, ce_ct_states, ce_structure
from scripts.experimental_sources import ce_mg


def _minors(b):
    """Unsigned products of singular values excluding one or two labels.

    Determinant signs are in phase. No rank truncation or inverse is used,
    so matrix elements survive one or two zero singular values.
    """
    u, d, vh = np.linalg.svd(b)
    phase = np.linalg.slogdet(u)[0] * np.linalg.slogdet(vh)[0]
    skipped = np.tile(d, (len(d), 1))
    np.fill_diagonal(skipped, 1.0)
    p = np.ones_like(skipped)
    p[:, 1:] = skipped[:, :-1].cumprod(axis=1)
    p[:, :-1] *= skipped[:, ::-1][:, :-1].cumprod(axis=1)[:, ::-1]
    return u, vh.T, phase, phase * d.prod(), skipped.prod(axis=1), p


def _spin(s, h, z, a, b):
    """One spin determinant pair in the common parent orbital coordinates."""
    sl = np.ix_(a, b)
    l, r, phase, overlap, first, second = _minors(s[sl])
    d = (l * (phase * first)) @ r.T
    # Z[aux,bra,ket] in corresponding orbitals. Exchange uses both
    # orientations, as this is a transition density.
    q = l.T @ z[:, a, :][:, :, b] @ r
    diag = q.diagonal(axis1=1, axis2=2)
    same = diag.T @ diag - np.einsum("qij,qji->ij", q, q)
    energy = np.vdot(d, h[sl]) + 0.5 * phase * np.vdot(second, same)
    return overlap, energy, d


def _natural(o, p, c):
    """Rotate each real occupied frame and particle frame *together* with X."""
    n, k = c.shape
    if not 0 < k <= n:
        raise ValueError("require one particle per retained singular direction")
    l, x, r = np.linalg.svd(c)
    frame = np.column_stack((o @ l, p @ r.T))
    slots = [np.arange(n) for _ in range(k + 1)]
    for i in range(k):
        slots[i + 1][i] = n + i
    return frame, slots, np.r_[1.0, x]


def _element(s, h, z, left, right):
    """S, H and spin-summed one-body transition density (bra index first).

    Each spin leg is either the unexcited determinant (0), or the full
    sum of column replacements (1). The two singlet contractions are
    (11,00) and (10,01). Neither promotion nor spin ordering is dropped.
    """
    a, ia, wa = _natural(*left)
    b, ib, wb = _natural(*right)
    t = a.T @ s @ b
    core = a.T @ h @ b
    factors = a.T @ (z @ b).transpose(1, 0, 2)
    sp = np.zeros((2, 2))
    hp = np.zeros_like(sp)
    dp = np.zeros((2, 2, *t.shape))
    for i, bra in enumerate(ia):
        for j, ket in enumerate(ib):
            r, c = int(i != 0), int(j != 0)
            w = wa[i] * wb[j]
            overlap, energy, density = _spin(t, core, factors, bra, ket)
            sp[r, c] += w * overlap
            hp[r, c] += w * energy
            dp[r, c][np.ix_(bra, ket)] += w * density
    aux = np.einsum("qij,abij->abq", factors, dp)
    d = np.zeros_like(t)
    overlap = energy = 0.0
    for x, y in (((1, 1), (0, 0)), ((1, 0), (0, 1))):
        overlap += sp[x] * sp[y]
        energy += hp[x] * sp[y] + hp[y] * sp[x] + aux[x] @ aux[y]
        d += dp[x] * sp[y] + dp[y] * sp[x]
    return float(overlap), float(energy), a @ d @ b.T


def _closed(h, z, g):
    v = g.T @ (z @ g).transpose(1, 0, 2)
    rho = np.trace(v, axis1=1, axis2=2)
    return float(2 * np.trace(g.T @ h @ g) + 2 * rho @ rho - np.vdot(v, v))


def _singles(s, g, v, state):
    o, p, c = state
    l, r, phase, w, first, _ = _minors(g.T @ s @ o)
    return w * ((l * (phase * first)) @ r.T @ c) @ (p.T @ s @ v)


def matrices(s, h, z, bath, ground, vir, states):
    """Exact signed matrix elements for real singlets on one AO Hamiltonian."""
    if not states or any(np.iscomplexobj(x) for x in (s, h, z, bath, ground, vir)):
        raise ValueError("finite real singlets required")
    n = ground.shape[1]
    if np.max(abs(s - s.T)) > 1e-11 or np.max(abs(h - h.T)) > 1e-11:
        raise ValueError("asymmetric AO operator")
    if not (
        h.shape == s.shape == (len(ground),) * 2
        and z.ndim == 3
        and z.shape[::2] == h.shape
        and vir.shape == (len(ground), len(ground) - n)
    ):
        raise ValueError("different AO spaces")
    frame = np.column_stack((ground, vir))
    if not np.linalg.norm(frame.T @ s @ frame - np.eye(len(s))) < 1e-9:
        raise ValueError("invalid ground metric")
    for o, p, c in states:
        if (
            any(np.iscomplexobj(x) for x in (o, p, c))
            or o.shape != ground.shape
            or len(p) != len(o)
            or c.shape != (n, p.shape[1])
            or not abs(np.vdot(c, c) - 1) < 1e-10
        ):
            raise ValueError("invalid real singlet coefficients")
        a = np.column_stack((o, p))
        if not (
            np.linalg.norm(a.T @ s @ a - np.eye(a.shape[1])) < 1e-9
            and np.linalg.norm(ground.T @ s @ p) < 1e-9
        ):
            raise ValueError("invalid orbital metric or ground exclusion")
    ground_dm = 2 * ground @ ground.T
    e0 = _closed(h, z, ground)
    m = len(states)
    metric = np.empty((m, m))
    out = np.empty_like(metric)
    field = np.zeros((m, m, 0 if bath is None else len(bath)))
    for i, j in zip(*np.tril_indices(m), strict=True):
        w, e, d = _element(s, h, z, states[i], states[j])
        if not abs(np.vdot(s, d) - 2 * n * w) < 1e-9:
            raise ArithmeticError("transition charge changed")
        metric[i, j] = metric[j, i] = w
        out[i, j] = out[j, i] = e - w * e0
        if bath is not None:
            delta = 0.5 * (d + d.T) - w * ground_dm
            field[i, j] = field[j, i] = bath @ ce_bath._pair(delta)
    if not (
        np.max(abs(metric.diagonal() - 1)) < 1e-10
        and np.linalg.eigvalsh(metric)[0] > 1e-10
    ):
        raise ArithmeticError("dependent or unnormalized NOCI states")
    singles = np.stack([_singles(s, ground, vir, state) for state in states])
    return metric, out, field, singles


def common(metric, frozen, field):
    """Variational equal-weight change of the exterior dipoles for this span."""
    q = np.einsum(
        "ji,ija->a", np.linalg.solve(metric, np.eye(len(metric))), field
    ) / len(metric)
    return frozen - field @ q + 0.5 * (q @ q) * metric, q


def _solve(metric, ham, field, singles, mu, hole, electron, span):
    e, c = eigh(ham, metric)
    if np.any(e <= 0) or np.any(np.diff(e) <= ce_bright._DEGENERACY_HA):
        raise ArithmeticError("nonpositive or unresolved CT multiplet")
    residual = np.linalg.norm(ham @ c - metric @ c * e)
    metric_error = np.linalg.norm(c.T @ metric @ c - np.eye(len(metric)))
    if not (residual < 1e-10 and metric_error < 1e-10):
        raise ArithmeticError("nonstationary NOCI solution")
    dip = c.T @ mu
    raw = mu.T @ np.linalg.solve(metric, mu)
    closure = np.linalg.norm(dip.T @ dip - raw)
    if not closure < 1e-10:
        raise ArithmeticError("missing transition strength")
    roots = []
    for i, x in enumerate(c.T):
        d = np.einsum("k,kij->ij", x, singles)
        w = float(np.vdot(d, d))
        if not 0 < w <= 1 + 1e-9:
            raise ArithmeticError("bad ground singles norm")
        fraction = float(np.linalg.norm(hole @ d @ electron[:, :7]) ** 2 / w)
        f = float(2 * e[i] * (dip[i] @ dip[i]) / 3)
        incoherent = float(2 * e[i] / 3 * ((x * x) @ np.sum(mu**2, axis=1)))
        field_x = np.einsum("i,ijq,j->q", x, field, x)
        roots.append(
            dict(
                energy_eV=float(e[i] * HARTREE_EV),
                coefficients=x.tolist(),
                overlap2=((metric @ x) ** 2).tolist(),
                mu_au=dip[i].tolist(),
                oscillator_strength=f,
                interference_f=f - incoherent,
                singles_weight=w,
                oxygen_p_to_4f=fraction,
                ct_singles_weight=float(np.linalg.norm(span.T @ d.ravel()) ** 2),
                bright_ct=bool(
                    fraction >= ce_bright._CT_MAJORITY and f > ce_bright._F_FLOOR
                ),
                source_norm=float(np.linalg.norm(field_x)),
            )
        )
    return dict(
        hamiltonian_Ha=ham.tolist(),
        metric_error=float(metric_error),
        residual_Ha=float(residual),
        closure_au2=float(closure),
        roots=roots,
    )


def panel(data, m):
    states = list(
        zip(data["occ"][:m], data["particles"][:m], data["amplitudes"][:m], strict=True)
    )
    args = [data[k] for k in ("s", "h", "z", "bath", "ground", "vir")]
    metric, frozen, field, singles = matrices(*args, states)
    length = data["ground"].T @ data["position"] @ data["vir"]
    mu = np.sqrt(2.0) * np.einsum("kij,aij->ka", singles, length)
    return metric, frozen, field, singles, mu


def _case(folder, row):
    t, cpu = perf_counter(), process_time()
    path = folder / f"ct{int(row['constrained'])}.npz"
    if ce_structure.sha(path) != row["sha256"]:
        raise ValueError("unmatched state snapshot")
    with np.load(path) as f:
        data = dict(f)
    metric, frozen, field, singles, mu = panel(data, 3)
    energies = (
        frozen.diagonal() - 0.5 * np.sum(field**2, axis=2).diagonal()
    ) * HARTREE_EV
    for k, ref in enumerate(row["endpoints"]):
        if not (
            abs(energies[k] - ref["energy_eV"]) < 1e-7
            and np.linalg.norm(mu[k] - ref["mu_au"]) < 1e-9
            and abs(metric[2, k] - ref["original_overlap"]) < 1e-9
        ):
            raise ArithmeticError("NOCI diagonal mismatch")
    panels = []
    for m in (2, 3):
        b, h, q = (x[:m, :m] for x in (metric, frozen, field))
        rest = (q, singles[:m], mu[:m], data["hole"], data["electron"], data["span"])
        avg, source = common(b, h, q)
        panels.append(
            dict(
                size=m,
                metric=b.tolist(),
                condition=float(np.linalg.cond(b)),
                ensemble_norm=float(np.linalg.norm(source)),
                frozen=_solve(b, h, *rest),
                ensemble=_solve(b, avg, *rest),
            )
        )
    return dict(
        constrained=row["constrained"],
        states=["anchor", "released", "ground-frame NTO"],
        separate_eV=energies.tolist(),
        mu_au=mu.tolist(),
        panels=panels,
        wall_s=perf_counter() - t,
        cpu_s=process_time() - cpu,
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def load_states(folder):
    states = json.loads((folder / "ct_states.json").read_bytes())
    expected = ce_ct_states.source()
    if not (
        states["source"] == json.loads(json.dumps(expected))
        and [r["constrained"] for r in states["results"]] == [False, True]
    ):
        raise ValueError("changed state preparation or CPU assignment")
    return states


def source(folder):
    files = (Path(__file__).resolve(), Path(ce_mg.__file__).resolve(), ce_mg.FACTS)
    sha = {str(f.relative_to(ce_ct_states.ROOT)): ce_structure.sha(f) for f in files}
    sha["docs/branch_physics/ce_ct_states.json"] = ce_structure.sha(
        folder / "ct_states.json"
    )
    return sha


def run(folder, db):
    t, cpu = perf_counter(), os.times()
    src = source(folder)
    states = load_states(folder)
    load = [os.getloadavg()[0]]
    with ProcessPoolExecutor(
        max_workers=2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        results = list(pool.map(_case, [folder] * 2, states["results"]))
    obs = ce_mg.read(db)["ct"]
    onset = 1e7 / obs["nm"] * HARTREE_EV / HARTREE_CM1
    if source(folder) != src:
        raise RuntimeError("changed calculation")
    load.append(os.getloadavg()[0])
    return dict(
        sha256=src,
        results=results,
        observation=obs,
        onset_eV=onset,
        wall_s=perf_counter() - t,
        cpu_with_children_s=sum(os.times()[:4]) - sum(cpu[:4]),
        load=load,
        load_ok=max(load) < 16,
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[3], run(Path(sys.argv[1]), sys.argv[2]))
