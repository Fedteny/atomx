"""Local La 5p-hole and 4f relaxation, replacing instantaneous polarization."""

import json
import resource
import time
from pathlib import Path

import numpy as np
from pyscf import lib

from atomx.properties.transitions import la_relaxation as rel
from docs.nist_dynamics import la, symmetry

prev = la.prev
digest = prev.digest
EV = la.EV
HERE = Path(__file__).resolve().parent


def sources():
    return {
        p.name: digest(p.read_bytes()) for p in (Path(__file__), Path(rel.__file__))
    }


def prepare(directory, asd):
    t = time.monotonic()
    (_, rotation, levels, source), meta = symmetry.prepare(directory, asd)
    if digest(asd.read_bytes()) != meta["NIST_sha256"]:
        raise ValueError("NIST La IV file mismatch")
    np.savez(
        directory / "atom.npz",
        rotation=rotation,
        levels=levels,
        source=source,
        info=json.dumps(meta, allow_nan=False),
    )
    print("gas", time.monotonic() - t, flush=True)


def local(job):
    tag, directory = job
    start = time.monotonic()
    bound = sources()
    with np.load(directory / "atom.npz") as f:
        rotation, levels = f["rotation"], f["levels"]
    mf, ground = prev.solve(tag, "main")
    atom, _ = prev.prior.solve("", "main")
    frame = prev.target(atom, 3)
    gas = prev.project(atom, frame)[0]
    basis, fo, fv, weight = la.donor(mf, frame)
    orbitals, occupied, particle, gap, metric, _ = prev.partition(mf, frame)
    nh, nv = len(occupied), len(particle)
    top = nh + nv
    # Keep only the explicit excitations and the rest of the donor response.
    b = np.empty((mf.with_df.get_naoaux(), top, len(orbitals) - 1))
    row = 0
    for pack in mf.with_df.loop(blksize=24):
        b[row : row + len(pack)] = (
            orbitals[:, :top].T @ lib.unpack_tril(pack) @ orbitals
        )
        row += len(pack)
    if row != len(b):
        raise ValueError("incomplete density fitting basis")
    h, f, t = b[:, :nh, :nh], b[:, nh:top, nh:top], b[:, :nh, nh:top]
    mat = np.asarray(prev.prior.lig.tda_blocks(occupied, particle, h, f, t)) * EV
    args = h[:, :3, :3], f, b[:, 3:nh, top:], gap
    resp = prev.prior.lig.reaction(*args)[1] * EV
    values = dict(gas=gas, mat=mat, resp=resp, metric=metric, basis=basis, fo=fo, fv=fv)
    hashes = {k: digest(a.tobytes()) for k, a in values.items()}
    ref = json.loads((la.HERE / "la.json").read_bytes())["films"][tag]["fragments"][
        "main"
    ]
    input_id = prev.fingerprint(mf)
    if input_id != ref["ground"]["atomic_input_sha256"]:
        raise ValueError("fragment basis or geometry changed")
    # Preserve the old byte gate separately. A new SCF can rotate degenerate
    # ligand orbitals. Rebuild the static operator on this exact SCF.
    reference_blocks, reference_static, reference_metric, _ = prev.project(mf, frame)
    for actual, check in (
        (mat, reference_blocks),
        (resp, reference_static),
        (metric, reference_metric),
    ):
        np.testing.assert_allclose(actual, check, rtol=0, atol=1e-10)
    if abs(ground["energy_Ha"] - ref["ground"]["energy_Ha"]) > 1e-8:
        raise ValueError("ground-state energy changed")
    local_h, _, _, _ = prev.rad.embed(
        mat[:, :63, :63],
        gas,
        np.zeros_like(resp),
        rotation,
        levels,
        metric,
        active=True,
    )
    print(
        tag,
        "local",
        np.linalg.eigvalsh(local_h)[[0, -1]],
        time.monotonic() - start,
        flush=True,
    )
    results = []
    for points in (20, 40):
        reaction, static = rel.dispersive_reaction(*args, local_h / EV, nodes=points)
        reaction *= EV
        np.testing.assert_allclose(
            static * EV, np.kron(np.eye(4), resp), rtol=0, atol=1e-9
        )
        results.append(reaction)
        print(
            tag,
            points,
            np.linalg.eigvalsh(reaction)[[0, -1]],
            time.monotonic() - start,
            flush=True,
        )
    delta = np.linalg.norm(results[0] - results[1], ord=2)
    eig = np.linalg.eigvalsh(reaction)
    changes = np.linalg.eigvalsh(reaction - static * EV)
    print(tag, "delta", delta, changes[[0, -1]], flush=True)
    if delta > 1e-4 or eig[-1] > 1e-8 or changes[0] < -1e-8:
        raise ArithmeticError("unconverged/nonpassive polarization")
    if bound != sources():
        raise RuntimeError("local source changed")
    meta = dict(
        tag=tag,
        sources=bound,
        fragment_sha256=hashes,
        archived_bytes_match=hashes == ref["fields"]["3"]["matrix_sha256"],
        ground=ground,
        atomic_input_sha256=input_id,
        reference_eV=np.linalg.eigvalsh(local_h)[0],
        donor_weight=weight,
        charge_states=len(reaction),
        ligand_pairs=gap.size,
        minimum_gap_eV=EV * gap.min(),
        quadrature_error_eV=delta,
        reaction_range_eV=eig[[0, -1]].tolist(),
        change_range_eV=changes[[0, -1]].tolist(),
        reaction_sha256=digest(reaction.tobytes()),
        local_h_sha256=digest(local_h.tobytes()),
        wall_s=time.monotonic() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    np.savez(
        directory / (tag + "_local.npz"),
        reaction=reaction,
        info=json.dumps(meta, allow_nan=False),
        **values,
    )
