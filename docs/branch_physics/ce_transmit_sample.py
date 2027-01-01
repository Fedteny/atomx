"""All-electronic radial probes for the film's 4f and 5d Kramers pairs.

One point per fresh process. Only the inner eight oxygens move. The vacuum
reference and the host share all primary and auxiliary functions at each q.
"""

import hashlib
import os
import resource
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import (
    ce_ct_vib,
    ce_environment,
    ce_grid128,
    ce_ionpanel,
    ce_lanes,
    ce_modes,
    ce_mutual,
    ce_mutual_panel,
    ce_outer,
    ce_shells,
    ce_structure,
    ce_survey,
)

Q = (0.0, -0.005, 0.005, -0.010, 0.010)
BASIS = "aug-cc-pvtz"
BASE = "804cc0e58c75b2eee9ca5e0d091a027a3c4eac13"


def source():
    s = ce_mutual_panel.source()
    for f in (__file__, ce_ct_vib.__file__, ce_lanes.__file__, ce_modes.__file__):
        p = Path(f).resolve()
        s["sha256"][str(p.relative_to(ce_outer.ROOT))] = ce_structure.sha(p)
    s.update(
        baseline=BASE,
        pyscf=version("pyscf"),
        inner=BASIS,
        aux=ce_outer.AUX,
        external_shells={
            "8": "32 frozen O, joint Lowdin, 160 dipoles",
            "16": "8 explicit variational O, 152 dipoles",
        },
    )
    return s


def sample(size, i, folder, out):
    s = source()
    if not (
        len(s["affinity"]) == 2
        and set(s["threads"].values()) == {"1"}
        and i in range(len(Q))
        and size in (8, 16)
    ):
        raise ValueError("pin two CPUs, one thread per kernel and use registered point")
    t, cpu, load = perf_counter(), os.times(), [os.getloadavg()[0]]
    atom, ion = ce_outer.restore(folder)
    shape, meta = ce_outer.structure("film")
    shape = ce_ct_vib._shift(shape, Q[i])
    if size == 8:
        m = ce_environment.molecule(shape[4][:8], oxygen_basis=BASIS)
        ops, nuc, audit = ce_lanes.field(m, shape, *ce_ionpanel.PRIMARY, 2)
        gas, h, g, ground = ce_lanes.solve(
            BASIS,
            ce_outer.AUX,
            shape=shape,
            extra=ops[:3].sum(axis=0),
            extra_nuclear=nuc,
            workers=2,
        )
        ground["outer"] = audit
        host = ground["host"]
        residual = host["gradient_Ha"]
    else:
        gas, g, _, h, ground = ce_mutual.solve(
            shape, "cc-pvdz", BASIS, ce_outer.AUX, workers=2
        )
        host = ground["free"]
        residual = host["retained_gradient_Ha"]
    load.append(os.getloadavg()[0])
    if not (
        residual < 1e-10
        and abs(h.e_tot - host["energy_Ha"]) < 1e-9
        and host["dipole_residual"] < 1e-10
        and ground["ghost"]["gradient_Ha"] < 1e-10
        and ground["gas"]["gradient_Ha"] < 1e-10
    ):
        raise ArithmeticError("unconverged reference")
    row, frame = ce_shells.optical(gas, h, g, atom)
    m = h.mol
    c = frame["host"]
    mu = -m.intor_symmetric("int1e_r", comp=3)
    local = (ce_modes._AXES @ mu.reshape(3, -1)).reshape(mu.shape)
    dip = c.T @ local @ c
    test = ce_grid128._bands(
        atom[2][[0, 6, 14, 18]], ce_survey._lift(row["matrix_Ha"]), ce_survey._lift(dip)
    )
    replay = ce_survey._delta(test, row["bands"])
    name = f"c{size}_{i}"
    path = out / (name + ".npz")
    with path.open("xb") as f:
        np.savez(f, c=c, mu=dip, diag=atom[2], matrix=row["matrix_Ha"])
    wall = perf_counter() - t
    if source() != s:
        raise RuntimeError("changed source")
    print(name, wall, row["bands"]["bands_cm1"][:2], flush=True)
    result = dict(
        source=s,
        geometry=meta,
        cluster=size,
        q_bohr=Q[i],
        ground=ground,
        mass_me=float(ce_ct_vib._mass()),
        basis_coords_sha256=hashlib.sha256(m.atom_coords().tobytes()).hexdigest(),
        frame_sha256=ce_structure.sha(path),
        ion_reference=ion["reference"],
        radial_sha=ce_structure.sha(folder / "radial.npz"),
        bands=row["bands"],
        replay=replay,
        wall_excluding_gw_s=wall,
        cpu_s=sum(os.times()[:4]) - sum(cpu[:4]),
        load=load + [os.getloadavg()[0]],
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    ce_structure.dump(out / (name + ".json"), result)


if __name__ == "__main__":
    sample(int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
