"""Check whether extending static polarization to transfer holes resolves transfer broadening."""

import json
import resource
import time
from pathlib import Path

import numpy as np
from pyscf import lib

from atomx.properties.transitions import ligand_reaction as reaction
from docs.nist_causal import la_local as model
from docs.nist_causal import la_scan
from docs.nist_poles import film, la

prev, EV, old, digest = model.prev, model.EV, model.old, model.digest


def sources():
    return la_scan.sources() | {
        p.name: digest(p.read_bytes())
        for p in (Path(__file__), Path(reaction.__file__))
    }


def prepare(directory, tag):
    start = time.monotonic()
    if lib.num_threads() != 1:
        raise ValueError("oversubscribed")
    before = sources()
    basis, _ = model.contract(3)
    atom, atom_info = model.solve(basis, "")
    frame = prev.target(atom, 3)
    gas = prev.project(atom, frame)[0]
    mf, ground = model.solve(basis, tag)
    projection, fo, fv, weight = la.la.donor(mf, frame)
    orbitals, occupied, particles, gap, metric, _ = prev.partition(mf, frame)
    nh, nv = len(occupied), len(particles)
    top = nh + nv
    b = np.empty((mf.with_df.get_naoaux(), top, orbitals.shape[1]))
    row = 0
    for pack in mf.with_df.loop(blksize=24):
        b[row : row + len(pack)] = (
            orbitals[:, :top].T @ lib.unpack_tril(pack) @ orbitals
        )
        row += len(pack)
    if row != len(b) or (nh, nv) != (48, 21):
        raise ValueError("fragment")
    h, f, t = b[:, :nh, :nh], b[:, nh:top, nh:top], b[:, :nh, nh:top]
    mat = np.asarray(prev.prior.lig.tda_blocks(occupied, particles, h, f, t)) * EV
    args = b[:, 3:nh, top:], gap
    full, particle, error = reaction.transfer_reaction(h, f, *args)
    _, local, _ = prev.prior.lig.reaction(h[:, :3, :3], f, *args)
    checked, _, _ = reaction.transfer_reaction(h[:, :3, :3], f, *args)
    np.testing.assert_allclose(local, checked, atol=1e-10, rtol=0)
    direct = full[:63, :63] - local
    donor = np.linalg.eigvalsh(direct) * EV
    bounds = np.linalg.eigvalsh(full) * EV
    if max(donor[-1], bounds[-1], EV * np.linalg.eigvalsh(particle)[-1]) > 1e-8:
        raise ArithmeticError("nonpassive reaction")
    fields = dict(mat=mat, gas=gas, fo=fo, fv=fv, basis=projection, metric=metric)
    with np.load(directory / f"{tag}_3_3.npz") as p:
        previous = json.loads(str(p["info"]))
        if (
            previous["sources"] != model.sources()
            or previous["tag"] != tag
            or previous["ground"]["input_sha256"] != ground["input_sha256"]
        ):
            raise ValueError("mismatched radial input")
        # Rebuild everything on the new SCF. Record byte identity separately.
        deltas = {k: float(np.max(abs(v - p[k]))) for k, v in fields.items()}
    fields.update(local=local * EV, full=full * EV, particle=particle * EV)
    info = dict(
        tag=tag,
        ground=ground,
        atom=atom_info,
        weight=weight,
        fragment_delta=deltas,
        response_residual=error,
        range_eV=bounds[[0, -1]].tolist(),
        new_intermediate_eV=donor[[0, -1]].tolist(),
        gap_eV=gap.min() * EV,
        response_pairs=gap.size,
        fragment_sha256={k: digest(v.tobytes()) for k, v in fields.items()},
        sources=before,
        wall_s=time.monotonic() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    if before != sources():
        raise ValueError("source changed")
    print(
        tag, deltas, donor[[0, -1]], bounds[[0, -1]], error, info["wall_s"], flush=True
    )
    np.savez(
        directory / f"{tag}_static.npz",
        info=json.dumps(info, allow_nan=False),
        **fields,
    )


def apply(full, particle, size):
    """Complete the spectator sector. It is orthogonal to physical donor charges."""
    from scipy.linalg import block_diag

    return block_diag(full, np.kron(np.eye(size), particle))


def run(directory, tag, site, mode):
    start = time.monotonic()
    before = sources()
    saved = film.load()
    group = saved["films"][tag]
    meta, x, y = la.scan_rows()[tag]
    with np.load(directory / f"{tag}_static.npz") as f:
        info = json.loads(str(f["info"]))
        values = {k: f[k] for k in info["fragment_sha256"]}
        if (
            info["sources"] != before
            or info["tag"] != tag
            or any(
                digest(v.tobytes()) != info["fragment_sha256"][k]
                for k, v in values.items()
            )
        ):
            raise ValueError("fragment identity")
    with np.load(directory / "atom.npz") as a:
        if any(
            digest(a[k].tobytes()) != d
            for k, d in saved["gas"]["matrix_sha256"].items()
        ):
            raise ValueError("atomic identity")
        levels, rot, source = a["levels"], a["rotation"], a["source"]
    block = np.asarray(
        group["host_eV"] if site == "host" else group["positions"][site]["bath_eV"]
    )
    mat = la.la.bath.replace_holes(
        values["mat"], values["fo"], values["fv"], values["basis"], block, "dynamic"
    )
    if mode == "full":
        op = apply(values["full"], values["particle"], 27)
    elif mode == "local":
        op = np.zeros_like(mat[0])
        op[:63, :63] = values["local"]
    elif mode == "block":
        op = apply(values["full"], values["particle"], 27)
        op[:63, 63:] = 0.0
        op[63:, :63] = 0.0
        op[:63, :63] = values["local"]
    else:
        raise ValueError("wrong mode")
    h, idx, c, _ = prev.rad.embed(
        mat + op,
        values["gas"],
        np.zeros((63, 63)),
        rot,
        levels,
        values["metric"],
        active=True,
    )
    del mat
    if np.max(abs(h - h.T)) > 1e-9:
        raise ValueError("non-Hermitian")
    e, v = np.linalg.eigh(h)
    err = 0.0
    for i in range(0, len(e), 256):
        err = max(
            err, np.max(abs(h @ v[:, i : i + 256] - v[:, i : i + 256] * e[i : i + 256]))
        )
    if err > 1e-8 or e[0] <= 0:
        raise ArithmeticError("invalid eigenpairs")
    p = v[idx].T @ c
    del v
    np.testing.assert_allclose(p.conj().T @ p, np.eye(84), rtol=0, atol=1e-9)
    d1 = c[:, :3]
    src = h[:, idx] @ d1
    peak = np.vdot(d1, src[idx]).real / 3
    weights = np.mean(abs(p[:, :3]) ** 2, axis=1)
    np.testing.assert_allclose(peak, e @ weights, atol=1e-9, rtol=0)
    local_square = np.linalg.norm(src[idx]) ** 2 / 3
    sigma = np.sqrt(local_square - peak**2)
    transfer = np.sqrt(np.linalg.norm(src) ** 2 / 3 - local_square)
    branch = [k == old.D2 for k, _ in old.BASIS]
    d2 = e @ np.mean(abs(p[:, branch]) ** 2, axis=1)
    del h
    rho, r = la_scan.emit(e, p, source, x)
    if tag == "lco":
        fine, _ = la_scan.emit(e, p, source, x, 32)
        r["quadrature"] = np.max(abs(fine - rho)) / np.max(rho)
        if r["quadrature"] > 1e-7:
            raise ArithmeticError("convolution")
    result = r | dict(
        d1_eV=peak,
        d1_error_eV=peak - old.rixs.FILMS[tag][1],
        d2_minus_d1_eV=d2 - peak,
        d1=dict(
            local_sigma_eV=sigma,
            transfer_sigma_eV=transfer,
            reaction_eV=np.vdot(d1, np.kron(np.eye(4), op[:63, :63]) @ d1).real / 3,
        ),
        absolute=old.compare(x, y, rho),
        maximum_eV=x[rho.argmax()],
        normalized_profile=(rho / r["window_fraction"]).tolist(),
        residual_eV=err,
        n=len(e),
        spectrum_range_eV=e[[0, -1]].tolist(),
        id=meta["id"],
        data_sha256=meta["data_sha256"],
        bath_sha256=digest(block.tobytes()),
        local_sha256=digest((directory / f"{tag}_static.npz").read_bytes()),
        wall_s=time.monotonic() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    if before != sources():
        raise ValueError("source changed")
    print(
        tag,
        site,
        mode,
        peak,
        r,
        result["absolute"],
        result["wall_s"],
        result["peak_KiB"],
        flush=True,
    )
    blob = dict(tag=tag, site=site, mode=mode, sources=before, result=result)
    (directory / f"{tag}_{site}_{mode}.json").write_text(
        json.dumps(blob, allow_nan=False)
    )


if __name__ == "__main__":
    import sys

    args = sys.argv[1:]
    if len(args) == 2:
        prepare(Path(args[0]), args[1])
    else:
        run(Path(args[0]), *args[1:])
