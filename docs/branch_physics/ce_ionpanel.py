"""CeO8 response to a common frozen occupied space across surrounding O sites."""

from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import (
    ce_batch,
    ce_compensation,
    ce_environment,
    ce_field_fast,
    ce_grid128,
    ce_host,
    ce_interion,
    ce_outer,
    ce_outer_exact,
    ce_precision,
    ce_shells,
    ce_structure,
    ce_survey,
)

BASE = "2b82de97ec86b8a2bb89740fc917a916b502a4be"
HERE = ce_outer.HERE
PRIMARY = ("cc-pvdz", 32)
AUG = ("aug-cc-pvdz", 32)
TZ = ("cc-pvtz", 32)
CASES = (1, 3, 0, 2, 4, 6, 7, 8, 9, 10, 11, 12)


def model(i):
    if i not in CASES:
        raise ValueError("unregistered ion panel")
    geo, basis, _ = ce_outer.model(i)
    specs = [PRIMARY]
    if i in (1, 3):
        specs.extend([AUG, TZ])
    if i == 1:
        specs.extend([("cc-pvdz", 8), ("cc-pvdz", 64)])
    return geo, basis, specs


def identity():
    s = ce_outer.fingerprint()
    for f in [
        __file__,
        ce_interion.__file__,
        ce_outer_exact.__file__,
        ce_batch.__file__,
        ce_compensation.__file__,
        HERE / "ce_outer.json",
        HERE / "ce_outer_exact.json",
    ]:
        path = Path(f).resolve()
        s["sha256"][str(path.relative_to(ce_outer.ROOT))] = ce_structure.sha(path)
    s.update(
        baseline=BASE,
        external_shells="joint Lowdin density and penalty, four-center exchange",
    )
    return s


def measure(i, db, folder):
    name, basis, specs = model(i)
    s = identity()
    if len(s["affinity"]) != 3 or set(s["threads"].values()) != {"1"}:
        raise ValueError("pin three CPUs, one thread per kernel")
    atom, ion = ce_outer.restore(folder)
    ref = json.loads((HERE / "ce_outer.json").read_bytes())
    if ion["reference"] != ref["gas"]["ion"]["reference"]:
        raise ValueError("different radial space")
    load = [os.getloadavg()[0]]
    start, cpu = perf_counter(), os.times()
    shape, meta = ce_outer.structure(name)
    site = hashlib.sha256(
        np.hstack([shape[1], shape[2][:, None]]).tobytes()
    ).hexdigest()
    old = ref["rows"][i]
    if old["structure"]["site_sha256"] != site or old["basis"] != basis:
        raise ValueError("different periodic structure or oxygen space")
    m = ce_environment.molecule(shape[4][:8], oxygen_basis=basis)
    variants = []
    fields = []
    for b, n in specs:
        ops, e, audit = ce_interion.field(m, shape, b, n, 3)
        load.append(os.getloadavg()[0])
        print("field", i, b, n, audit["direct_s"], flush=True)
        fields.append((ops[:3].sum(axis=0), e))
        variants.append((ops, audit, False))
        if i == 1 and (b, n) in (PRIMARY, AUG):
            # One changed component. Neither mixed field is a recommendation.
            fields.append((ops[[0, 1, 3]].sum(axis=0), e))
            variants.append((ops, audit, True))
    prep = perf_counter() - start
    calc = ce_field_fast.solve_fields(
        basis, ce_outer.AUX, shape=shape, fields=fields, workers=3
    )
    load.append(os.getloadavg()[0])
    rows = []
    frames = {}
    s0 = m.intor_symmetric("int1e_ovlp")
    mu = -m.intor_symmetric("int1e_r", comp=3)
    for j, ((gas, h, g, ground), (ops, audit, mixed)) in enumerate(
        zip(calc, variants, strict=True)
    ):
        for key in ("gas", "host", "ghost"):
            if (
                ground[key]["basis_sha256"]
                != old["variants"][0]["ground"][key]["basis_sha256"]
            ):
                raise ValueError("mismatched primary or auxiliary space")
        row, frame = ce_shells.optical(gas, h, g, atom)
        c = frame["host"]
        metric = {k: ce_grid128._metric(y, s0) for k, y in frame.items()}
        field = ce_survey._lift(row["matrix_Ha"])
        test = ce_grid128._bands(
            atom[2][[0, 6, 14, 18]], field, ce_survey._lift(c.T @ mu @ c)
        )
        replay = ce_survey._delta(test, row["bands"])
        u = np.linalg.eigh(field + np.diag(atom[2]))[1]
        frames[j] = (m, frame, u)
        projected = [ce_host._summary(c.T @ v @ c) for v in ops]
        rows.append(
            dict(
                row,
                ground=ground,
                exterior=audit,
                independent_penalty=mixed,
                projected=projected,
                metric=metric,
                replay=replay,
                cos2=ce_survey._overlap(0, j, frames)["doublet_cos2"],
            )
        )
        print("case", i, j, row["bands"]["bands_cm1"][:2], flush=True)
    obs, lab = ce_outer.studies(db, ion)
    for row in rows:
        b = row["bands"]
        b.update(ce_precision.score(b["bands_cm1"], obs, lab))
    elapsed = perf_counter() - start
    if s != identity():
        raise ValueError("source changed")
    return dict(
        index=i,
        source=s,
        structure=meta,
        site_sha256=site,
        basis=basis,
        aux=ce_outer.AUX,
        variants=rows,
        radial_sha=ce_structure.sha(folder / "radial.npz"),
        ion_reference=ion["reference"],
        field_s=prep,
        wall_excluding_gas_s=elapsed,
        cpu_s=sum(os.times()[:4]) - sum(cpu[:4]),
        load=load + [os.getloadavg()[0]],
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def compare(case, control):
    i = case["index"]
    old = next(r for r in control["cases"] if r["index"] == i)
    label = case["structure"]["geometry"]
    if label != old["geometry"]:
        raise ValueError("changed geometry")
    new = case["variants"][0]
    orig = old["rows"][0]
    for key in ("count", "basis", "primitive_sha256", "orbital_Ha"):
        if new["exterior"][key] != orig["outer"][key]:
            raise ValueError("changed exterior")
    key = label if i < 10 else "series"
    x, y = (r["bands"][key] for r in (orig, new))
    if x["observed_cm1"] != y["observed_cm1"]:
        raise ArithmeticError("unmatched observations")
    return dict(
        name=label,
        reference=key,
        observed=x["observed_cm1"],
        independent=x["relative"],
        joint=y["relative"],
        delta_cm1=np.subtract(y["error_cm1"], x["error_cm1"]).tolist(),
        within_one_percent=bool(max(map(abs, y["relative"])) <= 0.01),
    )


def combine(folder):
    rows = []
    s = json.loads(json.dumps(identity()))
    s.pop("affinity")
    for i in CASES:
        r = json.loads((folder / f"ion{i}.json").read_bytes())
        sig = r.pop("source")
        r["affinity"] = sig.pop("affinity")
        if sig != s or r["index"] != i or r["basis"] != model(i)[1]:
            raise ArithmeticError("mismatched calculation")
        rows.append(r)
    if len({row["radial_sha"] for row in rows}) != 1:
        raise ArithmeticError("mismatched gas")
    old = json.loads((HERE / "ce_outer_exact.json").read_bytes())
    sample = [compare(r, old) for r in rows if r["index"] >= 6]
    return dict(source=s, rows=rows, samples=sample)


if __name__ == "__main__":
    folder = Path(sys.argv[3])
    if sys.argv[1] == "combine":
        ce_structure.dump(sys.argv[2], combine(folder))
    else:
        i = int(sys.argv[1])
        ce_structure.dump(
            folder / f"ion{i}.json", measure(i, sys.argv[2], Path(sys.argv[4]))
        )
