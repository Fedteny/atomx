"""Fixed-cell periodic relaxation for optical Ce:YAG tests.

Prepare the 160 sites with Atomx. The optional relax command uses an
isolated CHGNet environment. The force model sees elements and positions,
not a prescribed Ce oxidation state. No spectrum enters this module.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

MODEL = "0.3.0"
FMAX = 0.01
SPECIES = ["Y"] * 24 + ["Al"] * 40 + ["O"] * 96


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inputs():
    from scipy.spatial.distance import cdist

    from docs.branch_physics import ce_compensation, ce_host

    shape = ce_host.geometry(False)
    cell, sites, _, old, _, _ = shape
    centre = int(np.argmin(np.linalg.norm(sites, axis=1)))
    d = cdist(old, sites)
    region = np.argmin(d, axis=1)
    if np.max(np.min(d, axis=1)) > 1e-8 or len(set(region)) != 22 or centre >= 24:
        raise ValueError("bad cage mapping")
    configs = {"host": {}, "Ce": {str(centre): "Ce"}}
    for coord in ("octahedral", "tetrahedral"):
        i, _ = ce_compensation.site(shape, coord)
        configs[coord] = {str(centre): "Ce", str(region[i]): "Mg"}
    return dict(
        cell_A=cell * ce_host.ANGSTROM,
        positions_A=(sites * ce_host.ANGSTROM).tolist(),
        centre=centre,
        region=region.tolist(),
        symbols=SPECIES,
        configs=configs,
    )


def species(data, case):
    symbols = data["symbols"].copy()
    for i, element in data["configs"][case].items():
        symbols[int(i)] = element
    return symbols


def relax(source):
    from importlib.metadata import version

    import chgnet
    import torch
    from ase import Atoms
    from ase.optimize import LBFGS
    from chgnet.model import CHGNet, CHGNetCalculator

    start = perf_counter()
    cpu = process_time()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    initial = json.loads(source.read_text())
    if initial["symbols"] != SPECIES:
        raise ValueError("YAG site list required")
    weights = Path(chgnet.__file__).resolve().parent / "pretrained" / MODEL
    (checkpoint,) = weights.glob("*.pth.tar")
    identity = dict(
        versions={
            k: version(k) for k in ("torch", "numpy", "pymatgen", "ase", "chgnet")
        },
        model=MODEL,
        weights_sha256=sha(checkpoint),
        source_sha256=sha(__file__),
        input_sha256=sha(source),
        fmax_eV_A=FMAX,
    )
    model = CHGNet.load(use_device="cpu", model_name=MODEL)
    result = {}
    for case in initial["configs"]:
        begin = perf_counter()
        a = Atoms(
            species(initial, case),
            positions=initial["positions_A"],
            cell=np.eye(3) * initial["cell_A"],
            pbc=True,
        )
        a.calc = CHGNetCalculator(model=model, use_device="cpu")
        f0 = a.get_forces()
        e0 = a.get_potential_energy()
        driver = LBFGS(a, logfile=None, maxstep=0.1)
        if not driver.run(fmax=FMAX, steps=200):
            raise ArithmeticError(f"{case} not stationary")
        f = a.get_forces()
        e = a.get_potential_energy()
        if not (np.linalg.norm(f, axis=1).max() < FMAX and e <= e0):
            raise ArithmeticError("unstable fixed cell geometry")
        result[case] = dict(
            symbols=a.get_chemical_symbols(),
            positions_A=a.positions.tolist(),
            forces_eV_A=f.tolist(),
            initial_eV=float(e0),
            final_eV=float(e),
            initial_max_force_eV_A=float(np.linalg.norm(f0, axis=1).max()),
            cycles=driver.nsteps,
            wall_s=perf_counter() - begin,
        )
        print(
            case,
            e - e0,
            np.linalg.norm(f, axis=1).max(),
            driver.nsteps,
            perf_counter() - begin,
            flush=True,
        )
    if (
        identity["source_sha256"] != sha(__file__)
        or identity["input_sha256"] != sha(source)
        or identity["weights_sha256"] != sha(checkpoint)
    ):
        raise RuntimeError("geometry dependencies changed")
    return dict(
        source=identity,
        initial=initial,
        structures=result,
        wall_s=perf_counter() - start,
        cpu_s=process_time() - cpu,
    )


def dump(path, data):
    with Path(path).open("x") as f:
        json.dump(data, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "prepare":
        dump(sys.argv[2], inputs())
    elif sys.argv[1] == "relax":
        dump(sys.argv[3], relax(Path(sys.argv[2])))
    else:
        raise ValueError("use prepare or relax")
