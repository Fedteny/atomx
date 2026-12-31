"""160-band Si from the same ABACUS setup as docs.gw_dyson.q_si."""

import hashlib
from pathlib import Path

import numpy as np

from atomx.embedding import band_optics
from atomx.methods.finite_q import BlochBlock
from docs.gw_dyson import q_si
from docs.gw_p0.si_projector import PSEUDO
from docs.non_xas.optics import digest

INPUT = "fc92c1012e6c690821d37c84ff2aece9711d88ba5e15fa6c47fe3d0b13b5c257"
STRU = "cae6c159732485c35ab520e8ace5302c4053c0b27d4981c61a574aefa23a3e4b"
BINARY = "f35438510e3059d1959d7383cebd0747b72cc28cdfc58a80a6a53bd0484b74f7"


def dataset(folder, n):
    out = Path(folder) / "OUT.ABACUS"
    paths = [folder / name for name in ("KPT", "INPUT", "STRU", "Si.UPF", "run.log")]
    paths.extend((out / "eig_occ.txt", out / "running_scf.log"))
    if (
        n not in (7, 14)
        or paths[0].read_text().split() != f"K_POINTS 0 Gamma {n} {n} {n} 0 0 0".split()
        or [digest(p) for p in paths[1:4]] != [INPUT, STRU, PSEUDO]
        or "SCF IS CONVERGED" not in paths[-1].read_text()
        or "UNIFORM GRID DIM          : 48 * 48 * 48" not in paths[4].read_text()
    ):
        raise ValueError("changed Si setup")
    e, occ = band_optics.read_eig_occ(paths[5])
    e -= e[:, :4].max()
    if (
        e.shape[1] != 160
        or e[:, 4].min() <= 0
        or np.any(occ[:, 4:])
        or np.any(occ[:, :4] != occ[:, :1])
        or e[:, -1].min() <= 120
        or min(abs(e - c).min() for c in (40, 80, 120)) < 1e-5
    ):
        raise ValueError("occupation, gap, or cutoff")
    ibz = []
    stars = {}
    for i, energy in enumerate(e):
        paths.append(out / f"wfk{i + 1}_pw.dat")
        w = band_optics.read_wavefunc(paths[-1])
        if (w["ikstot"], w["nkstot"], w["ecut"], w["nbands"]) != (i, len(e), 100, 160):
            raise ValueError("wrong PW metadata")
        if not i:
            b = w["rec"] * w["tpiba"]
            ops = list(q_si.diamond_operations(b))
        np.testing.assert_allclose(w["rec"] * w["tpiba"], b, atol=1e-10, rtol=0)
        g, _ = band_optics.signed_g(w["gidx"], (48,) * 3, w["rec"], w["tpiba"])
        k = w["k"] @ np.linalg.inv(w["rec"])
        np.testing.assert_allclose(k * n, np.rint(k * n), atol=1e-10, rtol=0)
        c = w["bands"]
        np.testing.assert_allclose(c @ c.conj().T, np.eye(len(c)), atol=1e-8, rtol=0)
        ibz.append((g, c, energy / q_si.EV))
        for m, t in ops:
            step = np.rint(k * n).astype(int) @ m
            key = tuple(step % n)
            if stars.setdefault(key, (i, m, t, step // n))[0] != i:
                raise ValueError("overlapping stars")
    k_full = np.array(list(stars)) / n
    maps = list(stars.values())
    np.testing.assert_allclose(
        np.bincount([v[0] for v in maps]), occ[:, 0] * n**3 / 2, atol=1e-10, rtol=0
    )

    def load(j):
        i, m, t, shift = maps[j]
        g0, c, en = ibz[i]
        g = g0 @ m + shift
        return BlochBlock(
            k_full[j], en, g, (c * np.exp(-2j * np.pi * (g @ t)))[:, None, :]
        )

    raw = hashlib.sha256()
    for p in paths:
        raw.update(f"{p.relative_to(folder)} {digest(p)}\n".encode())
    return (
        b,
        k_full,
        load,
        dict(
            n_irreducible=len(e),
            gap_eV=e[:, 4].min(),
            min_top_eV=e[:, -1].min(),
            inputs_sha256=raw.hexdigest(),
            scf_seconds=int(
                paths[4].read_text().split("TOTAL  Time  :")[-1].split()[0]
            ),
        ),
    )
