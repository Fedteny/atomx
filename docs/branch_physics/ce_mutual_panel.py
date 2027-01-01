"""Matched clamped and joint CeO16 responses, one fresh process per sample."""

import hashlib
import os
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from atomx.properties.transitions import la_radial
from docs.branch_physics import (
    ce_bath,
    ce_grid128,
    ce_highfield,
    ce_ionpanel,
    ce_mutual,
    ce_outer,
    ce_precision,
    ce_quickfield,
    ce_shells,
    ce_structure,
    ce_survey,
    ce_yag,
)

CONFIGS = (
    ("paterek", "cc-pvdz"),
    ("film", "cc-pvdz"),
    ("paterek", "aug-cc-pvdz"),
    ("film", "aug-cc-pvdz"),
)
INNER = "aug-cc-pvtz"


def source():
    s = ce_ionpanel.identity()
    for f in [
        __file__,
        ce_mutual.__file__,
        ce_quickfield.__file__,
        ce_bath.__file__,
        ce_highfield.__file__,
        ce_yag.__file__,
        la_radial.__file__,
    ]:
        p = Path(f).resolve()
        s["sha256"][str(p.relative_to(ce_outer.ROOT))] = ce_structure.sha(p)
    s.update(
        baseline="72cb5c2b9801b204cbfbbddb356d4a8f1712460d",
        external_shells="8 explicit O, joint DF-RHF, no penalty; 152 induced dipoles",
    )
    return s


def sample(i, db, folder):
    if i not in range(len(CONFIGS)):
        raise ValueError("unknown sample")
    name, ext = CONFIGS[i]
    s = source()
    if len(s["affinity"]) != 4 or set(s["threads"].values()) != {"1"}:
        raise RuntimeError("pin four cores and single-threaded BLAS")
    t, cpu, load = perf_counter(), os.times(), [os.getloadavg()[0]]
    atom, ion = ce_outer.restore(folder)
    shape, meta = ce_outer.structure(name)
    site = hashlib.sha256(
        np.hstack([shape[1], shape[2][:, None]]).tobytes()
    ).hexdigest()
    gas, g, clamp, free, ground = ce_mutual.solve(shape, ext, INNER, ce_outer.AUX)
    load.append(os.getloadavg()[0])
    m = free.mol
    mu = -m.intor_symmetric("int1e_r", comp=3)
    frames, rows = {}, {}
    for key, h in (("clamped", clamp), ("free", free)):
        row, frame = ce_shells.optical(gas, h, g, atom)
        c = frame["host"]
        field = ce_survey._lift(row["matrix_Ha"])
        test = ce_grid128._bands(
            atom[2][[0, 6, 14, 18]], field, ce_survey._lift(c.T @ mu @ c)
        )
        row["replay"] = ce_survey._delta(test, row["bands"])
        row["metric"] = {
            k: ce_grid128._metric(y, h.get_ovlp()) for k, y in frame.items()
        }
        frames[key] = (m, frame, np.linalg.eigh(field + np.diag(atom[2]))[1])
        rows[key] = row
        print(name, ext, key, row["bands"]["bands_cm1"][:2], flush=True)
    overlap = ce_survey._overlap("clamped", "free", frames)
    if not overlap["retained"]:
        raise ArithmeticError("changed parent doublets")
    obs, lab = ce_outer.studies(db, ion)
    for row in rows.values():
        b = row["bands"]
        row["score"] = ce_precision.score(b["bands_cm1"], obs, lab)[name]
        row["ratio"] = b["oscillator_strength"][1] / b["oscillator_strength"][0]
    elapsed = perf_counter() - t
    if s != source():
        raise RuntimeError("source changed")
    return dict(
        index=i,
        source=s,
        structure=meta,
        site_sha256=site,
        inner=INNER,
        outer=ext,
        aux=ce_outer.AUX,
        ground=ground,
        variants=rows,
        overlap=overlap,
        radial_sha=ce_structure.sha(folder / "radial.npz"),
        ion_reference=ion["reference"],
        wall_excluding_gw_s=elapsed,
        cpu_s=sum(os.times()[:4]) - sum(cpu[:4]),
        load=load + [os.getloadavg()[0]],
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    ce_structure.dump(
        sys.argv[4], sample(int(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
    )
