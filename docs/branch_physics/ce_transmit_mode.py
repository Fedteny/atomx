"""Recover one clamped breathing curvature and transported E1 derivatives.

V(R) is the embedded host energy plus the lowest counterpoise-corrected
attachment eigenvalue. The additive free-ion energy is constant. Balance
the force at the supplied cage with one common linear term. Keep separate
slopes for the seven initial and two final doublets. No Ce4+ CT force
constant or experimental vibronic displacement enters this calculation.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag

from atomx.constants import HARTREE_CM1
from docs.branch_physics import (
    ce_aimp,
    ce_environment,
    ce_mutual,
    ce_outer,
    ce_structure,
    ce_survey,
)
from docs.branch_physics import (
    ce_transmit_sample as sample,
)

HERE = ce_outer.HERE
INPUT = {8: "ce_light_film.json", 16: "ce_joint_light_film.json"}


def align(u, v, cross):
    """Positive polar alignment within each distinct Kramers doublet."""
    z = u.conj().T @ cross @ v
    if not (z.shape == (24, 24) and np.linalg.norm(z, 2) < 1 + 1e-10):
        raise ValueError("invalid spinor overlap")
    rotation = []
    weights = []
    for i in range(0, 24, 2):
        a, s, bh = np.linalg.svd(z[i : i + 2, i : i + 2])
        if not s[-1] ** 2 > 0.5:
            raise ArithmeticError("ambiguous doublet transport")
        rotation.append((a @ bh).conj().T)
        weights.append(float(s[-1] ** 2))
    return v @ block_diag(*rotation), weights


def amplitude(u, mu):
    """Cartesian amplitudes as a 7 x 2 x (3*2*2) array."""
    y = u[:, 14:18].conj().T @ ce_survey._spin_map(mu) @ u[:, :14]
    return y.reshape(3, 2, 2, 7, 2).transpose(3, 1, 0, 2, 4).reshape(7, 2, 12)


def _operators(u, terms):
    if terms.shape != (15, 5, 3, 12, 12):
        raise ValueError("expected static and fourteen driven responses")
    bare = amplitude(u, terms[0, 0])
    static = amplitude(u, terms[0].sum(0))

    def driven(count):
        return np.array(
            [
                amplitude(u, t[:count].sum(0))[i // 2, i % 2]
                for i, t in enumerate(terms[1:])
            ]
        ).reshape(7, 2, 12)

    return dict(bare=bare, static=static, exterior_only=driven(2), dynamic=driven(5))


def _read(folder, size, i):
    path = folder / f"c{size}_{i}.npz"
    r = json.loads(path.with_suffix(".json").read_bytes())
    if not (
        r["frame_sha256"] == ce_structure.sha(path)
        and r["cluster"] == size
        and r["q_bohr"] == sample.Q[i]
        and r["peak_KiB"] < 11 * 2**20
    ):
        raise ValueError("changed local displacement frame or resource cap")
    shape, meta = ce_outer.structure("film")
    shape = sample.ce_ct_vib._shift(shape, sample.Q[i])
    if size == 8:
        m = ce_environment.molecule(shape[4][:8], oxygen_basis=sample.BASIS)
    else:
        m = ce_mutual._molecule(
            shape, ce_aimp.centers(shape, 8), sample.BASIS, "cc-pvdz", False
        )
    if not (
        r["geometry"] == meta
        and hashlib.sha256(m.atom_coords().tobytes()).hexdigest()
        == r["basis_coords_sha256"]
    ):
        raise ValueError("unmatched coordinate")
    with np.load(path) as f:
        return r, m, dict(f)


def derive(size, folder, n=5, *, optical=None, allow_affinity_change=False):
    from pyscf import gto

    if n not in (3, 5):
        raise ValueError("need symmetric stencil")
    if optical is None:
        optical = json.loads((HERE / INPUT[size]).read_bytes())
    ref = optical["frame"]
    thermal = optical["prediction"]["thermal"]
    nu = np.array(thermal["lines_cm1"])
    e, u = np.linalg.eigh(
        np.diag(optical["diagonal"]) + ce_survey._lift(optical["increment"])
    )
    terms = np.array(optical["tensors"])
    amplitudes = _operators(u, terms)
    metric = nu / (3 * HARTREE_CM1)

    def gram(a, b):
        return (metric * (a.conj() * b).real.sum(axis=-1)).tolist()

    f = {key: gram(v, v) for key, v in amplitudes.items()}
    for key, v in f.items():
        if not np.allclose(v, thermal["models"][key]["f"], atol=1e-11, rtol=0):
            raise ValueError("unmatched signed amplitude")
    potential = []
    gaps = []
    dipoles = []
    points = []
    source = None
    for i in range(n):
        row, m, y = _read(folder, size, i)
        s = row.pop("source")
        row["affinity"] = s["affinity"]
        if allow_affinity_change and source is not None:
            s = dict(s, affinity=source["affinity"])
        host = row["ground"]["host" if size == 8 else "free"]
        ev, v = np.linalg.eigh(np.diag(y["diag"]) + ce_survey._lift(y["matrix"]))
        if not (
            np.array_equal(y["diag"], optical["diagonal"])
            and row["radial_sha"] == ref["radial_sha"]
            and row["ion_reference"] == ref["reference"]
            and np.max(abs(ev[::2] - ev[1::2])) < 1e-11
        ):
            raise ValueError("changed parent grid or state")
        if i == 0:
            source = s
            mo, co = m, y["c"]
            if not (
                np.max(abs(y["matrix"] - optical["increment"])) < 1e-10
                and np.max(abs(y["mu"] - terms[0, 0])) < 1e-10
                and all(
                    abs(row["ground"][k]["energy_Ha"] - ref["ground"][k]["energy_Ha"])
                    < 1e-8
                    for k in ("gas", "ghost", "host" if size == 8 else "free")
                )
            ):
                raise ValueError("unmatched central frame")
        elif s != source:
            raise ValueError("source drift")
        overlap = co.T @ gto.intor_cross("int1e_ovlp", mo, m) @ y["c"]
        v, weights = align(u, v, ce_survey._spin_map(overlap))
        potential.append(host["energy_Ha"] + ev[0])
        gaps.append((ev[:18:2] - ev[0]) * HARTREE_CM1)
        dipoles.append(amplitude(v, y["mu"]))
        points.append(
            dict(
                row,
                cos2=weights,
                attachment_Ha=ev[:18:2].tolist(),
                potential_Ha=float(potential[-1]),
            )
        )
    if not np.linalg.norm(dipoles[0] - amplitudes["bare"]) < 1e-9:
        raise ArithmeticError("changed dipole gauge")

    def stencil(interval):
        left, right = 2 * interval - 1, 2 * interval
        q = sample.Q[right]
        force = (
            (potential[left] + potential[right] - 2 * potential[0]) * HARTREE_CM1 / q**2
        )
        if not force > 0:
            raise ArithmeticError("unstable breathing")
        slope = (gaps[right] - gaps[left]) / (2 * q)
        curvature = (gaps[right] + gaps[left] - 2 * gaps[0]) / q**2
        derivative = (dipoles[right] - dipoles[left]) / (2 * q)
        return dict(
            step_bohr=q,
            force_cm1_bohr2=float(force),
            gradient_Ha_bohr=float((potential[right] - potential[left]) / (2 * q)),
            slopes_cm1_bohr=slope.tolist(),
            gap_curvatures_cm1_bohr2=curvature.tolist(),
            square=gram(derivative, derivative),
            cross={k: gram(v, derivative) for k, v in amplitudes.items()},
        )

    mode = stencil(1)
    if n == 5:
        coarse = stencil(2)

        def error(k):
            return float(
                np.linalg.norm(np.subtract(mode[k], coarse[k]))
                / np.linalg.norm(mode[k])
            )

        mode.update(
            coarse=coarse,
            relative_change={
                k: error(k) for k in ("force_cm1_bohr2", "slopes_cm1_bohr", "square")
            },
        )
    mass = points[0]["mass_me"]
    mode.update(
        cell_A=points[0]["geometry"]["cell_A"],
        mass_me=mass,
        omega_cm1=float(np.sqrt(mode["force_cm1_bohr2"] * HARTREE_CM1 / mass)),
        cluster=size,
        f=f,
        lines_cm1=nu.tolist(),
        points=points,
        wall_excluding_gw_s=sum(r["wall_excluding_gw_s"] for r in points),
    )
    return source, mode


def collect(folder, sizes):
    modes = {}
    old = None
    for size in sizes:
        source, modes[str(size)] = derive(size, folder)
        if old is not None and old != source:
            raise ValueError("mixed solver provenance")
        old = source
    if source["sha256"] != sample.source()["sha256"]:
        raise ValueError("changed probes")
    for f in [__file__, *(HERE / INPUT[n] for n in sizes)]:
        p = Path(f).resolve()
        source["sha256"][str(p.relative_to(ce_outer.ROOT))] = ce_structure.sha(p)
    return dict(source=source, modes=modes)


if __name__ == "__main__":
    ce_structure.dump(
        sys.argv[2], collect(Path(sys.argv[1]), [int(x) for x in sys.argv[3:]])
    )
