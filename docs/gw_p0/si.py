"""Silicon finite-q moment and high-empty-band checks on independent SCF runs."""

import argparse
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from atomx.embedding.density_vertices import q_partners, transition_density_q
from atomx.methods.gw_moments import scalar_head
from docs.gw_dyson import q_si as qs
from docs.gw_p0 import si_fresh as sf
from docs.gw_p0 import si_projector as sp
from docs.non_xas import optics

HERE = Path(__file__).resolve().parent
CUTS = (40, 80, 120)


def audit_velocity(kb, block, b):
    """Independently differentiate the interband Vnl matrix at frozen states."""

    def potential(shift):
        y = kb.overlaps(block, b, shift)
        return np.einsum("cat,vat,t->cv", y[4:].conj(), y[:4], kb.strength)

    step = 1e-5
    fd = np.stack(
        [(potential(x) - potential(-x)) / (2 * step) for x in step * np.eye(3)], axis=2
    )
    v = kb.velocity(block, b)
    return float(np.max(abs(fd - v)))


def commutator(kb, a, z, q, b, wrap):
    """Check (Ec-Ev)rho = [T+Vnl,rho] on low bands from the external solver."""
    occ = slice(0, 4)
    emp = (z.energy_ha > 0) & (z.energy_ha * qs.EV < 20)
    c = a.coefficients[occ, 0]

    def density(x):
        return transition_density_q(
            z.coefficients[emp, 0],
            x,
            z.miller,
            a.miller,
            np.zeros((1, 3), int),
            wrap=wrap,
        )[:, :, 0]

    delta = density(c) * (z.energy_ha[emp, None] - a.energy_ha[occ])
    v = q @ b
    kinetic = density(c * (((a.miller + a.k_fractional) @ b) @ v + v @ v / 2))
    phase = np.exp(2j * np.pi * sp.TAU @ wrap)

    def contract(shift):
        final = kb.overlaps(z, b, shift - v)[emp]
        initial = kb.overlaps(a, b, shift, count=4)
        return np.einsum(
            "cam,vam->cv", final.conj() * phase[None, :, None] * kb.strength, initial
        )

    nonlocal_term = contract(v) - contract(np.zeros(3))
    return [float(np.linalg.norm(delta - kinetic - x)) for x in (0, nonlocal_term)]


def spectrum(g, local):
    y = g.solve(np.r_[0j, qs.OM / qs.EV + 1j * optics.ETA])
    loss = y.loss[1:]
    m0, m1 = g.polarization.moments()
    coeff = m1[0, 0].real
    if abs(m0[0, 0]) > 1e-7 or min(loss) < -1e-9 or y.max_solve_residual > 1e-9:
        raise ArithmeticError("charge, loss or solve")
    return dict(
        raw_moment_ha2=coeff,
        ratio_to_local=coeff / local,
        static=y.epsilon[0, 0, 0].real,
        maximum_eV=qs.OM[loss.argmax()],
        peak_eV=qs.peak_position(loss),
        window_fraction=2
        / np.pi
        * trapezoid(qs.OM / qs.EV * loss, qs.OM / qs.EV)
        / coeff,
        loss=loss.tolist(),
    )


def run(folder, n, tag):
    start = time.perf_counter()
    cpu = time.process_time()
    loads = os.getloadavg()[0]
    b, k, load, meta = sf.dataset(folder, n)
    kb = sp.read(folder / "Si.UPF")
    t1 = time.perf_counter()
    q = qs.TRANSFER[tag]
    m = scalar_head(
        mesh=[n] * 3,
        k_fractional=k,
        reciprocal=b,
        q_fractional=q,
        nocc=4,
        spin_multiplicity=2,
        load=load,
        nonlocal_trace=kb.expectation,
    )
    t2 = time.perf_counter()
    rows = []
    for cut in CUTS:
        explicit = m.projection(cut / qs.EV)
        closed, tail = m.reciprocal_tail(cut / qs.EV)
        rows.append(
            dict(
                cut_eV=cut,
                poles=len(explicit.polarization.rows),
                direct=spectrum(explicit, m.local_ha2),
                quadrature=spectrum(closed, m.local_ha2),
                tail_eV=tail.energy_ha * qs.EV,
                tail_weight_ha=tail.weight_ha,
                tail_static_bounds=tail.static_bounds,
            )
        )
    end = time.perf_counter()
    cpu = time.process_time() - cpu
    load_end = os.getloadavg()[0]
    j, u = q_partners(k, [n] * 3, q)
    ids = [0, 1, len(k) // 2, int(np.flatnonzero(u.any(axis=1))[-1])]
    comm = [commutator(kb, load(i), load(j[i]), q, b, u[i]) for i in ids]
    vel = [audit_velocity(kb, load(i), b) for i in ids]
    return dict(
        mesh=n,
        direction=tag,
        q_bohr_inverse=np.linalg.norm(q @ b),
        source=meta,
        local_ha2=m.local_ha2,
        target_ha2=m.target_ha2,
        nonlocal_ratio=m.nonlocal_ratio,
        cases=rows,
        probes=ids,
        commutator_ha=comm,
        velocity_error=vel,
        seconds=[t1 - start, t2 - t1, end - t2, end - start],
        cpu=cpu,
        loads=[loads, load_end],
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("mesh", type=int, choices=(7, 14))
    p.add_argument("tag", choices=qs.TRANSFER)
    args = p.parse_args()
    print(json.dumps(run(args.folder, args.mesh, args.tag), allow_nan=False))
