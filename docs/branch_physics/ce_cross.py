"""Matched augmentation tests of the EFG and film structures.

Complete the 2x2 panel for each sample. The primary aug-TZ x DZ point is
already in ce_ionpanel. No fitting, transfer of density or retargeting.
"""

import hashlib
import json
import os
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import (
    ce_environment,
    ce_field_fast,
    ce_grid128,
    ce_interion,
    ce_ionpanel,
    ce_outer,
    ce_precision,
    ce_shells,
    ce_structure,
    ce_survey,
)


def identity():
    s = ce_ionpanel.identity()
    p = Path(__file__).resolve()
    s["sha256"][str(p.relative_to(ce_outer.ROOT))] = ce_structure.sha(p)
    return s


def measure(i, db, folder, panel):
    if i not in (8, 9):
        raise ValueError("expected EFG or film")
    s = identity()
    if len(s["affinity"]) != 3 or set(s["threads"].values()) != {"1"}:
        raise ValueError("pin three CPUs, one thread per kernel")
    prev = json.loads((panel / f"ion{i}.json").read_bytes())
    atom, ion = ce_outer.restore(folder)
    geo, inner, _ = ce_ionpanel.model(i)
    shape, meta = ce_outer.structure(geo)
    site = hashlib.sha256(
        np.hstack([shape[1], shape[2][:, None]]).tobytes()
    ).hexdigest()
    orig = prev["variants"][0]
    ident = ce_ionpanel.identity()
    ident["affinity"] = prev["source"]["affinity"]
    if not (
        prev["site_sha256"] == site
        and prev["index"] == i
        and prev["basis"] == inner
        and prev["source"] == json.loads(json.dumps(ident))
        and prev["radial_sha"] == ce_structure.sha(folder / "radial.npz")
        and prev["aux"] == ce_outer.AUX
        and not orig["independent_penalty"]
    ):
        raise ValueError("unmatched sample")
    obs, lab = ce_outer.studies(db, ion)
    start, cpu = perf_counter(), os.times()
    load = [os.getloadavg()[0]]
    rows = []
    for basis, specs in (
        (inner, [ce_ionpanel.AUG]),
        ("aug-cc-pvqz", [ce_ionpanel.PRIMARY, ce_ionpanel.AUG]),
    ):
        m = ce_environment.molecule(shape[4][:8], oxygen_basis=basis)
        fields = []
        audits = []
        for b, n in specs:
            ops, e, audit = ce_interion.field(m, shape, b, n, 3)
            fields.append((ops[:3].sum(axis=0), e))
            audits.append(audit)
            print(geo, basis, b, audit["direct_s"], flush=True)
            load.append(os.getloadavg()[0])
        sol = ce_field_fast.solve_fields(
            basis, ce_outer.AUX, shape=shape, fields=fields, workers=3
        )
        s0 = m.intor_symmetric("int1e_ovlp")
        mu = -m.intor_symmetric("int1e_r", comp=3)
        for (gas, h, g, ground), audit in zip(sol, audits, strict=True):
            row, frame = ce_shells.optical(gas, h, g, atom)
            c = frame["host"]
            metric = {k: ce_grid128._metric(y, s0) for k, y in frame.items()}
            check = ce_grid128._bands(
                atom[2][[0, 6, 14, 18]],
                ce_survey._lift(row["matrix_Ha"]),
                ce_survey._lift(c.T @ mu @ c),
            )
            replay = ce_survey._delta(check, row["bands"])
            b = row["bands"]
            b.update(ce_precision.score(b["bands_cm1"], obs, lab))
            if b[geo]["observed_cm1"] != orig["bands"][geo]["observed_cm1"]:
                raise ArithmeticError("changed observations")
            rows.append(
                dict(
                    row,
                    ground=ground,
                    basis=basis,
                    exterior=audit,
                    metric=metric,
                    replay=replay,
                )
            )
            print(geo, basis, audit["basis"], b[geo]["relative"], flush=True)
        del sol
        load.append(os.getloadavg()[0])
    if identity() != s:
        raise ValueError("source changed")
    return dict(
        source=s,
        index=i,
        structure=meta,
        site_sha256=site,
        aux=ce_outer.AUX,
        radial_sha=prev["radial_sha"],
        variants=rows,
        load=load,
        wall_excluding_gas_s=perf_counter() - start,
        cpu_s=sum(os.times()[:4]) - sum(cpu[:4]),
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    i = int(sys.argv[1])
    panel = Path(sys.argv[3])
    ce_structure.dump(
        panel / f"cross{i}.json", measure(i, sys.argv[2], Path(sys.argv[4]), panel)
    )
