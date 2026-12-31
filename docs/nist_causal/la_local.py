"""La³⁺-specific contracted 4f radial augmentation in the LaO9 response."""

import json
import resource
import time
from pathlib import Path

import numpy as np
from pyscf import gto, lib, scf

from docs.nist_poles import film, la, la_local

prev = la.prev
old = la.la.old
EV = la.EV
digest = prev.digest
HERE = Path(__file__).resolve().parent
BASE = "def2-qzvp"


def sources():
    return la.sources() | {
        str(p.name): digest(p.read_bytes())
        for p in (Path(__file__), la.HERE / "la.json", la.HERE / "la_bath.npz")
    }


def solve(basis, tag):
    sites = [("La", np.zeros(3))]
    if tag:
        sites += [("O", v) for v in old.cage(*old.LATTICE[tag])]
    mol = gto.M(
        atom=sites,
        unit="Bohr",
        charge=-15 if tag else 3,
        basis={"La": basis, "O": "def2-tzvp"} if tag else {"La": basis},
        ecp={"La": BASE},
        max_memory=1900,
        verbose=0,
    )
    if mol.nelectron != (98 if tag else 8) or mol.atom_nelec_core(0) != 46:
        raise ValueError("changed La ECP or electron count")
    mf = scf.RHF(mol).density_fit(auxbasis=prev.prior.AUX)
    meta = {}
    if tag:
        v, u, meta = prev.embedded(mol, tag)
        h = mf.get_hcore() - v
        enuc = mol.energy_nuc() + mol.atom_charges() @ u
        mf.get_hcore = lambda *args: h
        mf.energy_nuc = lambda *args: enuc
    mf.conv_tol = 1e-10
    mf.conv_tol_grad = 2e-6
    mf.max_cycle = 220
    mf.chkfile = None
    mf.kernel()
    if not mf.converged:
        mf.diis_space = 16
        mf.kernel(dm0=mf.make_rdm1())
    c = mf.mo_coeff
    n = mol.nelectron // 2
    gap = mf.mo_energy[n] - mf.mo_energy[n - 1]
    grad = np.linalg.norm(2 * c[:, n:].T @ mf.get_fock() @ c[:, :n])
    if not (mf.converged and grad < 1e-5 and gap > 0 and np.all(mf.mo_occ[:n] == 2)):
        raise ArithmeticError("nonstationary SCF")
    np.testing.assert_allclose(
        c.T @ mf.get_ovlp() @ c, np.eye(len(c)), atol=1e-8, rtol=0
    )
    return mf, dict(
        meta,
        input_sha256=prev.fingerprint(mf),
        energy_Ha=mf.e_tot,
        gradient_Ha=grad,
        gap_Ha=gap,
        cycles=mf.cycles,
        nao=len(c),
    )


def radial(atom, frame):
    r2 = atom.mol.intor_symmetric("int1e_r2")
    q = frame[:, 4:]
    radii = np.sqrt(np.diag(q.T @ r2 @ q)).reshape(-1, 7)
    if np.max(np.ptp(radii, axis=1)) > 1e-7:
        raise ArithmeticError("incomplete f symmetry")
    return radii.mean(axis=1).tolist()


def contract(zeta):
    """Generate a radial contraction from La and no crystal/film data."""
    base = gto.basis.load(BASE, "La")
    if not zeta:
        return base, None
    primitives = [r for r in gto.basis.load(f"dyallv{zeta}z", "Ce") if r[0] == 3]
    if not all(r[1] == 0 and r[2][1] == 1 and len(r) == 3 for r in primitives):
        raise ValueError("uncontracted spin-free f shell required")
    shell = [[3, r[2]] for r in primitives]
    atom, meta = solve([r for r in base if r[0] != 3] + shell, "")
    frame = prev.target(atom, 1)
    ids = prev.prior.angular_ids(atom.mol, 3).reshape(-1, 7)
    coefficients = frame[ids[:, 0], 4]
    contracted = [3, *[[r[1][0], v] for r, v in zip(shell, coefficients, strict=True)]]
    meta.update(shell=contracted, probe_rms_bohr=radial(atom, frame)[0])
    return base + [contracted], meta


def local(directory, tag, zeta=3, count=3):
    start = time.monotonic()
    before = sources()
    if lib.num_threads() != 1:
        raise ValueError("single thread required")
    saved = film.load()
    with np.load(directory / "atom.npz") as a:
        levels, rot = a["levels"], a["rotation"]
        reference = json.loads(str(a["info"]))
        reference["matrix_sha256"] = {
            k: digest(a[k].tobytes()) for k in ("rotation", "source", "levels")
        }
        if reference != saved["gas"]:
            raise ValueError("gas identity")
    basis, probe = contract(zeta)
    atom, gas_state = solve(basis, "")
    frame = prev.target(atom, count)
    rms = radial(atom, frame)
    gas = prev.project(atom, frame)[0]
    print(tag, zeta, count, rms, flush=True)
    mf, ground = solve(basis, tag)
    projection, fo, fv, weight = la.la.donor(mf, frame)
    orbitals, occupied, particles, gap, metric, weights = prev.partition(mf, frame)
    nh, nv = len(occupied), len(particles)
    top = nh + nv
    b = np.empty((mf.with_df.get_naoaux(), top, orbitals.shape[1]))
    row = 0
    for pack in mf.with_df.loop(blksize=24):
        b[row : row + len(pack)] = (
            orbitals[:, :top].T @ lib.unpack_tril(pack) @ orbitals
        )
        row += len(pack)
    if row != len(b):
        raise ArithmeticError("incomplete density fitting")
    h, f, t = b[:, :nh, :nh], b[:, nh:top, nh:top], b[:, :nh, nh:top]
    mat = np.asarray(prev.prior.lig.tda_blocks(occupied, particles, h, f, t)) * EV
    args = h[:, :3, :3], f, b[:, 3:nh, top:], gap
    resp = prev.prior.lig.reaction(*args)[1] * EV
    size = 3 * nv
    h0, _, c, meta = prev.rad.embed(
        mat[:, :size, :size], gas, np.zeros_like(resp), rot, levels, metric, active=True
    )
    print(
        tag,
        "active",
        meta["active_weights"],
        "ground",
        ground,
        "d1",
        np.trace(c[:, :3].conj().T @ h0 @ c[:, :3]) / 3,
        flush=True,
    )
    values = []
    for nodes in (20, 40):
        reaction, static = la_local.rel.dispersive_reaction(*args, h0 / EV, nodes=nodes)
        np.testing.assert_allclose(
            static * EV, np.kron(np.eye(4), resp), atol=1e-9, rtol=0
        )
        values.append(reaction * EV)
    delta = np.linalg.norm(values[1] - values[0], ord=2)
    reaction = values[1]
    eig = np.linalg.eigvalsh(reaction)
    if not (
        delta < 1e-4
        and eig[-1] < 1e-8
        and np.linalg.eigvalsh(reaction - static * EV)[0] > -1e-8
    ):
        raise ArithmeticError("nonpassive or unconverged reaction")
    payload = dict(
        mat=mat,
        gas=gas,
        fo=fo,
        fv=fv,
        basis=projection,
        metric=metric,
        reaction=reaction,
    )
    if before != sources():
        raise ValueError("source drift")
    info = dict(
        tag=tag,
        zeta=zeta,
        count=count,
        gas_state=gas_state,
        ground=ground,
        probe=probe,
        rms_bohr=rms,
        weights=weights,
        active=meta,
        donor_weight=weight,
        reaction_eV=eig[[0, -1]].tolist(),
        quadrature_error_eV=delta,
        local_sha256=digest(h0.tobytes()),
        fragment_sha256={k: digest(v.tobytes()) for k, v in payload.items()},
        sources=before,
        wall_s=time.monotonic() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    np.savez(
        directory / f"{tag}_{zeta}_{count}.npz",
        info=json.dumps(info, allow_nan=False),
        **payload,
    )
    print(tag, delta, info["wall_s"], info["peak_KiB"], flush=True)


if __name__ == "__main__":
    import sys

    local(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
