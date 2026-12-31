"""Explicit A-site substitution. Real time-reversal k meshes and spin-degenerate PBE."""

import json
import resource
import time
from pathlib import Path

import numpy as np
from pyscf import lib
from pyscf.dft import libxc
from pyscf.pbc import dft, gto, tools
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.special import expit

from docs.nist_dynamics import la

DOPANTS = {"lcco": "Ca", "lsco": "Sr", "lbco": "Ba"}
SOURCE = Path(__file__).resolve()


def cell(tag):
    dopant = DOPANTS[tag]
    host = la.cell(tag, 50)
    c = gto.Cell()
    c.a = np.diag([3, 1, 1]) @ host.a
    c.atom = [(s, r + t * host.a[0]) for t in range(3) for s, r in host.atom]
    c.atom[0] = dopant, c.atom[0][1]
    c.basis = host.basis | {dopant: "gth-dzvp-molopt-sr"}
    c.pseudo = "gth-pbe"
    c.ke_cutoff = 50
    c.precision = 1e-7
    c.max_memory = 1900
    c.verbose = 0
    # Cell.spin marks odd electron parity. Occupations below are spin restricted.
    c.spin = 1
    c.build()
    c.mesh = c.mesh + c.mesh % 2
    if c.nelectron != 341 or list(c._pseudo[dopant][0]) != [4, 6] or c.nao != 450:
        raise ValueError("wrong explicit dopant basis or stoichiometry")
    return c


def tiled_grid(c, k):
    """Same PBE grid and kinetic cutoff as the host, tile temporary AO arrays."""
    grid = c.get_uniform_grids()
    blocks = list(lib.prange(0, len(grid), 4096))
    ao = np.empty((len(k), 4, len(grid), c.nao))
    for j, point in enumerate(k):
        for a, b in blocks:
            ao[j, :, a:b] = la.real(
                dft.numint.eval_ao(c, grid[a:b], kpt=point, deriv=1)
            )
    cg = tools.get_coulG(c)
    weight = c.vol / len(grid)

    def evaluate(d):
        rho = np.zeros((4, len(grid)))
        for z, di in zip(ao, d, strict=True):
            for a, b in blocks:
                rho[:, a:b] += np.einsum("pgi,gi->pg", z[:, a:b], z[0, a:b] @ di)
        rho /= len(k)
        rho[1:] *= 2
        v = libxc.eval_xc_eff("PBE", rho, deriv=1)
        v[0] += tools.ifft(tools.fft(rho[0], c.mesh) * cg, c.mesh).real
        v[0] *= 0.5
        out = np.zeros_like(d)
        for z, f in zip(ao, out, strict=True):
            for a, b in blocks:
                f += z[0, a:b].T @ np.einsum("pgi,pg->gi", z[:, a:b], v[:, a:b])
        return weight * (out + out.transpose(0, 2, 1)), rho[0].sum() * weight

    return evaluate


def occupations(e, number):
    def filling(mu):
        return 2 * expit((mu - e) / la.SIGMA)

    mu = brentq(
        lambda x: filling(x).sum() / len(e) - number,
        e.min() - 1,
        e.max() + 1,
        xtol=1e-14,
    )
    return filling(mu), mu


def solve(job):
    tag, directory = job
    start = time.monotonic()
    source = la.prev.digest(SOURCE.read_bytes())
    c = cell(tag)
    k = c.make_kpts([1, 2, 1])
    s = la.real(c.pbc_intor("int1e_ovlp", hermi=1, kpts=k))
    mf = dft.KRKS(c, k)
    mf.xc = "PBE"
    pm = mf.get_hcore(kpts=np.concatenate([k, -k]))
    pair = (pm[: len(k)] + pm[len(k) :]) / 2
    h = 0.5 * (pair.real + pair.real.transpose(0, 2, 1))
    d = la.real(mf.get_init_guess(key="minao"))
    print(tag, c.mesh, "core", time.monotonic() - start, flush=True)
    evaluate = tiled_grid(c, k)
    hist = []
    diis = lib.diis.DIIS()
    diis.space = 12
    for step in range(1, 131):  # noqa: B007
        v, n = evaluate(d)
        f = h + v
        err = f @ d @ s
        err -= err.transpose(0, 2, 1).copy()
        trial = diis.update(f, err)
        e, u = map(
            np.asarray,
            zip(*(eigh(a, b) for a, b in zip(trial, s, strict=True)), strict=True),
        )
        occ, mu = occupations(e, c.nelectron)
        dm = (u * occ[:, None, :]) @ u.transpose(0, 2, 1)
        change = np.linalg.norm(dm - d)
        hist.append([np.linalg.norm(err), change, mu])
        print(
            tag,
            step,
            hist[-1],
            time.monotonic() - start,
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            flush=True,
        )
        if np.linalg.norm(err) < 1e-7 and change < 1e-6:
            break
        d = 0.6 * dm + 0.4 * d
    else:
        raise ArithmeticError("SCF")
    v, n = evaluate(dm)
    residual = np.linalg.norm(
        u.transpose(0, 2, 1) @ (h + v) @ u - np.eye(c.nao) * e[:, None, :]
    )
    number = np.einsum("kij,kji->", s, dm) / len(k)
    if not residual < 1e-5 or abs(number - 341) > 1e-8 or abs(n - 341) > 0.01:
        raise ArithmeticError(f"SCF {number} {n} {residual}")
    if source != la.prev.digest(SOURCE.read_bytes()):
        raise RuntimeError("SCF source drift")
    report = dict(
        tag=tag,
        dopant=DOPANTS[tag],
        mesh=c.mesh.tolist(),
        k=c.get_scaled_kpts(k).tolist(),
        cycles=step,
        history=hist,
        cutoff_Ha=50,
        k_pair_difference_Ha=np.max(abs(pm[: len(k)] - pm[len(k) :])),
        pair_imag_Ha=np.max(abs(pair.imag)),
        residual_Ha=residual,
        integrated_number=n,
        electrons=number,
        mu_Ha=mu,
        bands=e.tolist(),
        occupations=occ.tolist(),
        source_sha256=source,
        operator_sha256=la.prev.digest((h + v).tobytes() + s.tobytes()),
        states_sha256=la.prev.digest(u.tobytes() + s.tobytes()),
        wall_s=time.monotonic() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    np.savez(
        directory / (tag + ".npz"), u=u, s=s, info=json.dumps(report, allow_nan=False)
    )
