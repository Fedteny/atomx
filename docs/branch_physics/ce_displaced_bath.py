"""Exact real two-dimensional state-specific polarization extrema.

At fixed optimized nonorthogonal determinants eliminate the classical field
variationally for each normalized real linear combination. All stationary
points follow from a quartic in exp(2 i theta). The resulting electronic
states need not be mutually orthogonal. No vibrational matrix or oscillator
strength sum is assembled from different stationary fields.
"""

from __future__ import annotations

import json
import os
import resource
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import eigh

from atomx.constants import HARTREE_EV
from docs.branch_physics import (
    ce_compensation,
    ce_ct_mix,
    ce_ct_states,
    ce_ct_vib,
    ce_defect,
    ce_displaced,
    ce_displaced_vib,
    ce_structure,
    ce_valence,
)


def stationary(s, h, q):
    """Extrema of x'Hx - |x'Qx|²/2 on x'Sx=1 modulo overall sign."""
    if not (
        s.shape == h.shape == (2, 2)
        and q.ndim == 3
        and q.shape[:2] == (2, 2)
        and all(
            np.isrealobj(m)
            and np.isfinite(m).all()
            and np.linalg.norm(m - m.swapaxes(0, 1)) < 1e-10
            for m in (s, h, q)
        )
        and np.linalg.eigvalsh(s)[0] > 1e-10
    ):
        raise ValueError("invalid two-state field")
    common, _ = ce_ct_mix.common(s, h, q)
    _, c = eigh(common, s)
    z = np.einsum("ki,kla,lj->ija", c, q, c)
    a = (z[0, 0] + z[1, 1]) / 2
    b = (z[0, 0] - z[1, 1]) / 2
    d = z[0, 1]
    g = c.T @ h @ c
    # beta=2 theta. q(x)=a+b cos beta + d sin beta. E is a real
    # trigonometric polynomial of order two in beta.
    u = (g[0, 0] - g[1, 1]) / 2 - a @ b
    v = g[0, 1] - a @ d
    w = (d @ d - b @ b) / 4
    t = -0.5 * (b @ d)
    # beta derivative times 2 exp(2 i beta).
    poly = np.array([2 * (t + 1j * w), v + 1j * u, 0, v - 1j * u, 2 * (t - 1j * w)])
    if not np.linalg.norm(poly) > 1e-12:
        raise ArithmeticError("flat electronic problem")
    roots = np.roots(poly)
    distance = np.abs(np.abs(roots) - 1)
    if np.any((distance > 1e-9) & (distance < 1e-6)):
        raise ArithmeticError("unresolved unit-circle root")
    real = roots[distance <= 1e-9]
    if len(real) not in (2, 4):
        raise ArithmeticError("unresolved stationary directions")
    states = []
    for zeta in real:
        beta = np.angle(zeta)
        x = c @ np.array([np.cos(beta / 2), np.sin(beta / 2)])
        field = np.einsum("i,ija,j->a", x, q, x)
        f = h - q @ field
        lagrange = x @ f @ x
        energy = lagrange + 0.5 * (field @ field)
        residual = np.linalg.norm(c.T @ (f @ x - lagrange * s @ x))
        second = -4 * (
            u * np.cos(beta)
            + v * np.sin(beta)
            + 4 * (w * np.cos(2 * beta) + t * np.sin(2 * beta))
        )
        if not (
            abs(x @ s @ x - 1) < 1e-10 and residual < 1e-10 and abs(second) > 1e-10
        ):
            raise ArithmeticError("degenerate or nonstationary extremum")
        states.append(
            dict(
                energy_eV=float(HARTREE_EV * energy),
                coefficients=x.tolist(),
                gradient_Ha=float(2 * residual),
                curvature_Ha=float(second),
                dipole_change_norm=float(np.linalg.norm(field)),
                overlap2=((c.T @ s @ x) ** 2).tolist(),
                endpoint_overlap2=((s @ x) ** 2).tolist(),
            )
        )
    states.sort(key=lambda r: r["energy_eV"])
    coeff = np.array([r["coefficients"] for r in states])
    gram = coeff @ s @ coeff.T
    if not (
        states[0]["curvature_Ha"] > 0 > states[-1]["curvature_Ha"]
        and np.max(abs(gram - np.eye(len(states)))) < 1 - 1e-10
    ):
        raise ArithmeticError("unresolved extrema")
    return dict(states=states, gram=gram.tolist())


def _point(parent, folder, i):
    row, states, snap = ce_displaced_vib.load(folder, i)
    tag = int(row["constrained"])
    path = parent / f"ct{tag}.npz"
    if (
        ce_structure.sha(path)
        != json.loads((parent / "ct_states.json").read_bytes())["results"][tag][
            "sha256"
        ]
    ):
        raise ValueError("changed ground reference")
    with np.load(path) as data:
        o, v = [snap["mapper"] @ data[k] for k in ("ground", "vir")]
    case = json.loads(ce_defect.FILE.read_bytes())
    if tag:
        case = ce_valence.checked(
            json.loads(Path(ce_valence.__file__).with_suffix(".json").read_bytes())
        )
    shape, site = ce_defect.lattice(case, "octahedral")
    trial = ce_ct_vib._shift(shape, row["q_bohr"])
    _, mol, boundary = ce_compensation.region(
        trial, site["site_index"], "Mg", "def2-svp"
    )
    bath = ce_compensation._bath(mol, boundary, trial, 0.75)[-1]
    s = mol.intor_symmetric("int1e_ovlp")
    if not np.linalg.norm(s - snap["s"]) < 1e-10:
        raise ValueError("changed AO metric")
    # Recompute only spin-resolved transition densities. The previously
    # determined full frozen electronic Hamiltonian is reused unchanged.
    b, _, q, _ = ce_ct_mix.matrices(
        s, np.zeros_like(s), np.empty((len(s), 0, len(s))), bath, o, v, states
    )
    h = np.array(row["frozen_Ha"])
    ensemble, _ = ce_ct_mix.common(b, h, q)
    endpoint = np.diag(h) - 0.5 * np.sum(q**2, axis=2).diagonal()
    if not (
        np.linalg.norm(b - row["metric"]) < 1e-10
        and np.linalg.norm(ensemble - row["ensemble_Ha"]) < 1e-10
        and np.linalg.norm(endpoint - [a["energy_Ha"] for a in row["endpoints"]]) < 1e-9
    ):
        raise ArithmeticError("different transition density or polarization")
    result = stationary(b, h, q)
    e = eigh(ensemble, b, eigvals_only=True) * HARTREE_EV
    bounds = endpoint * HARTREE_EV
    low, high = result["states"][0]["energy_eV"], result["states"][-1]["energy_eV"]
    if not (
        low <= min(e[0], bounds.min()) + 1e-9
        and bounds.max() <= high + 1e-9 <= e[1] + 2e-9
    ):
        raise ArithmeticError("nonvariational field extremum")
    gram = q.reshape(4, -1) @ q.reshape(4, -1).T
    return dict(
        index=i,
        q_bohr=row["q_bohr"],
        constrained=row["constrained"],
        frozen_Ha=h.tolist(),
        metric=b.tolist(),
        source_gram_Ha=gram.tolist(),
        ensemble_eV=e.tolist(),
        endpoint_eV=bounds.tolist(),
        **result,
    )


def run(parent, folder):
    start, cpu = perf_counter(), process_time()
    src = ce_displaced.source(parent)
    expected = json.loads((folder / "timing.json").read_bytes())["source"]
    if len(src["affinity"]) != 1 or expected != dict(
        src, affinity=expected["affinity"]
    ):
        raise ValueError("pin one core and use matching parents")
    entries = (
        Path(__file__),
        Path(ce_displaced_vib.__file__),
        Path(ce_displaced.__file__),
    )
    for path in entries:
        src["sha256"][str(path.resolve().relative_to(ce_ct_states.ROOT))] = (
            ce_structure.sha(path)
        )
    load = [os.getloadavg()[0]]
    results = [_point(parent, folder, i) for i in range(2 * len(ce_displaced.POINTS))]
    for path, digest in src["sha256"].items():
        if ce_structure.sha(ce_ct_states.ROOT / path) != digest:
            raise RuntimeError("source changed")
    load.append(os.getloadavg()[0])
    return dict(
        source=src,
        results=results,
        load=load,
        wall_s=perf_counter() - start,
        cpu_s=process_time() - cpu,
        load_ok=max(load) < 16,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[3], run(Path(sys.argv[1]), Path(sys.argv[2])))
