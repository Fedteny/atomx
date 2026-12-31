"""Same finite-q RPA local fields with a 120 eV conduction window at fixed k."""

import argparse
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from atomx.embedding import band_bse
from atomx.methods import finite_q as fq
from atomx.methods.gw_moments import GroupedPoles
from docs.gw_dyson import q_si as qs
from docs.gw_p0 import si_fresh as sf
from docs.non_xas import optics


def run(folder, direction, grouped=True, *, builder=fq.build_screening):
    start = time.perf_counter()
    cpu = time.process_time()
    loadavg = os.getloadavg()[0]
    n = 7
    b, k, loader, meta = sf.dataset(folder, n)
    q = qs.TRANSFER[direction]
    fields, _ = band_bse.g_sphere(b, q @ b, qs.GMAX)

    def load(i):
        block = loader(i)
        cut = sum(block.energy_ha * qs.EV < 120)
        return fq.BlochBlock(
            block.k_fractional,
            block.energy_ha[:cut],
            block.miller,
            block.coefficients[:cut],
        )

    t1 = time.perf_counter()
    direct = builder(
        mesh=[n] * 3,
        k_fractional=k,
        reciprocal=b,
        q_fractional=q,
        fields=fields,
        nocc=4,
        spin_multiplicity=2,
        load=load,
    )
    p = direct.polarization
    model = (
        fq.FiniteQScreening(q, b, fields, GroupedPoles(p.energy_ha, p.rows))
        if grouped
        else direct
    )
    t2 = time.perf_counter()
    z = np.r_[0j, qs.OM / qs.EV + 1j * optics.ETA]
    y = model.solve(z)
    m0, m1 = p.moments()
    h = model.head
    coeff = (m1 + m0 @ m0)[h, h].real
    loss = y.loss[1:]
    head = -(1 / y.epsilon[1:, h, h]).imag
    window = 2 / np.pi * trapezoid(qs.OM / qs.EV * loss, qs.OM / qs.EV)
    if y.max_solve_residual > 1e-9 or loss.min() < -1e-9:
        raise ArithmeticError("loss or inverse")
    end = time.perf_counter()
    seconds_cpu = time.process_time() - cpu
    loads = [loadavg, os.getloadavg()[0]]
    check = np.array([0, 1, 140, 220, 321])
    residual = np.max(abs(direct.solve(z[check]).epsilon - y.epsilon[check]))
    if residual > 1e-9:
        raise ArithmeticError("grouped poles")
    return dict(
        grouped=grouped,
        source=meta,
        direction=direction,
        mesh=n,
        cutoff_eV=120,
        raw=len(p.energy_ha),
        unique=len(np.unique(p.energy_ha)),
        fields=len(fields),
        f_local=coeff / (4 * np.pi * 8 * abs(np.linalg.det(b)) / (2 * np.pi) ** 3),
        window_fraction=window / coeff,
        loss=loss.tolist(),
        head=head.tolist(),
        maximum_eV=qs.OM[np.argmax(loss)],
        peak_eV=qs.peak_position(loss),
        inverse_residual=y.max_solve_residual,
        direct_residual=residual,
        seconds=[t1 - start, t2 - t1, end - t2, end - start],
        cpu=seconds_cpu,
        loads=loads,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("direction", choices=qs.TRANSFER)
    p.add_argument("--direct", action="store_true")
    a = p.parse_args()
    print(json.dumps(run(a.folder, a.direction, not a.direct), allow_nan=False))
