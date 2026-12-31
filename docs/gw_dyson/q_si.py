"""Fresh scalar Si finite-q RPA from ABACUS NC wavefunctions. See q.md."""

import argparse
import hashlib
import itertools
import json
import re
import resource
import time
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from atomx.embedding import band_bse, band_optics
from atomx.methods import finite_q as fq
from docs.non_xas import optics

EV = band_optics.EV_PER_HA
TRANSFER = {"100": np.array([0, 3, 3]) / 7, "111": np.array([3, 3, 3]) / 7}
TRANSFER.update({"100_s": np.array([0, 2, 2]) / 7, "111_s": np.array([2, 2, 2]) / 7})
EXPERIMENT_Q = {"100": 0.53, "111": 0.45}
OM = np.arange(321) / 8
GMAX = 1.55


def diamond_operations(b):
    """Conventional signed permutations and the diamond sublattice exchange."""
    tau = np.full(3, 0.25)
    for order in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            rotation = np.eye(3)[list(order)] * signs
            m = b @ rotation @ np.linalg.inv(b)
            np.testing.assert_allclose(m, np.rint(m), rtol=0, atol=1e-10)
            shift = tau if np.prod(signs) < 0 else np.zeros(3)
            # Fractional positions transform by the inverse transpose of m.
            t2 = tau @ np.linalg.inv(m.T) + shift
            np.testing.assert_allclose(
                (t2 - (tau - shift)), np.rint(t2 - (tau - shift)), rtol=0, atol=1e-10
            )
            yield np.rint(m).astype(int), shift


def dataset(folder, n):
    """Unfold a Gamma-centered irreducible mesh. No stored interpolated bands."""
    out = folder / "OUT.ABACUS"
    if "SCF IS CONVERGED" not in (out / "running_scf.log").read_text():
        raise ValueError("unconverged SCF")
    if (
        folder / "KPT"
    ).read_text().split() != f"K_POINTS 0 Gamma {n} {n} {n} 0 0 0".split():
        raise ValueError("wrong grid or shift")
    paths = [folder / p for p in ("KPT", "INPUT", "STRU", "Si.UPF", "run.log")]
    paths.append(out / "eig_occ.txt")
    hashes = [optics.digest(p) for p in paths[1:4]]
    if hashes != [
        "448a0aa1b48856288a7a02e88cbc4c34aa2528f08ed4a1406d87d82c5521888f",
        "cae6c159732485c35ab520e8ace5302c4053c0b27d4981c61a574aefa23a3e4b",
        "6ab22ac0f3309ea597fc4a0c634d11b9c81e1c3a99d9d504eebee2b79a5d699b",
    ]:
        raise ValueError("review the Si input, crystal symmetry and pseudopotential")
    pattern = r"UNIFORM GRID DIM\s*:\s*(\d+)\s*\*\s*(\d+)\s*\*\s*(\d+)"
    fft = np.array(re.search(pattern, (folder / "run.log").read_text()).groups(), int)
    e, occ = band_optics.read_eig_occ(out / "eig_occ.txt")
    e -= e[:, :4].max()
    if (
        np.any(occ[:, 4:])
        or not np.all(occ[:, :4] == occ[:, :1])
        or np.min(e[:, -1]) <= 40
        or np.min(np.abs(e - 40)) < 1e-3
    ):
        raise ValueError("wrong occupation or virtual space truncated at cutoff")
    ibz, images = [], {}
    for i in range(len(e)):
        path = out / f"wfk{i + 1}_pw.dat"
        paths.append(path)
        w = band_optics.read_wavefunc(path)
        if (w["ikstot"], w["nkstot"], w["ecut"], w["nbands"]) != (i, len(e), 100, 44):
            raise ValueError("inconsistent wavefunction metadata")
        if i == 0:
            b = w["rec"] * w["tpiba"]
            ops = list(diamond_operations(b))
        np.testing.assert_allclose(w["rec"] * w["tpiba"], b, rtol=0, atol=1e-10)
        g, _ = band_optics.signed_g(w["gidx"], fft, w["rec"], w["tpiba"])
        k = w["k"] @ np.linalg.inv(w["rec"])
        np.testing.assert_allclose(k * n, np.rint(k * n), rtol=0, atol=1e-9)
        keep = e[i] < 40
        ibz.append((g, w["bands"][keep], e[i, keep] / EV))
        for m, t in ops:
            steps = np.rint(k * n).astype(int) @ m
            cell = tuple(steps % n)
            if cell in images and images[cell][0] != i:
                raise ValueError("overlapping stars")
            images.setdefault(cell, (i, m, t, steps // n))
    if len(images) != n**3:
        raise ValueError("missing full-grid points")
    k_full = np.array(list(images)) / n
    maps = list(images.values())
    np.testing.assert_allclose(
        np.bincount([a[0] for a in maps]), occ[:, 0] * n**3 / 2, rtol=0, atol=1e-10
    )

    def load(j):
        i, m, t, shift = maps[j]
        g0, c, en = ibz[i]
        g1 = g0 @ m + shift
        # Common Bloch phase exp(-2 pi i k.t) cancels from each outer product.
        phase = np.exp(-2j * np.pi * (g1 @ t))
        return fq.BlochBlock(k_full[j], en, g1, (c * phase)[:, None, :])

    raw = hashlib.sha256()
    for p in paths:
        raw.update(f"{p.relative_to(folder)} {optics.digest(p)}\n".encode())
    return (
        b,
        k_full,
        load,
        dict(
            n_irreducible=len(e),
            gap_eV=float(e[:, 4:].min()),
            min_top_eV=float(e[:, -1].min()),
            inputs_sha256=raw.hexdigest(),
        ),
    )


def peak_position(y):
    """Schülke et al. Eq. 13, linear flank crossings adjacent to the maximum."""
    j = np.argmax(y)
    centres = []
    for level in y[j] * (0.5 + np.arange(21) / 60):
        lo = np.flatnonzero(y[:j] < level)[-1]
        hi = j + np.flatnonzero(y[j:] < level)[0]
        a = np.interp(level, y[lo : lo + 2], OM[lo : lo + 2])
        b = np.interp(level, y[hi - 1 : hi + 1][::-1], OM[hi - 1 : hi + 1][::-1])
        centres.append(0.5 * (a + b))
    return float(np.mean(centres))


def report(folder, n, direction, save_head=None):
    start = time.perf_counter()
    b, k, load, inputs = dataset(folder, n)
    q = TRANSFER[direction]
    fields, _ = band_bse.g_sphere(b, q @ b, GMAX)
    built = time.perf_counter()
    model = fq.build_screening(
        mesh=[n] * 3,
        k_fractional=k,
        reciprocal=b,
        q_fractional=q,
        fields=fields,
        nocc=4,
        spin_multiplicity=2,
        load=load,
    )
    ready = time.perf_counter()
    h = model.head
    z = np.r_[0j, OM / EV + 1j * optics.ETA]
    result = model.solve(z)
    loss = result.loss[1:]
    bare = -(1 / result.epsilon[1:, h, h]).imag
    n_val = 8 * abs(np.linalg.det(b)) / (2 * np.pi) ** 3
    m0, m1 = model.polarization.moments()
    coeff = (m1 + m0 @ m0)[h, h].real
    f_window = 2 / np.pi * trapezoid(OM / EV * loss, OM / EV)
    ms = result.inverse[0]
    if (
        result.max_solve_residual > 1e-9
        or loss.min() < -1e-9
        or np.max(np.abs(ms - ms.conj().T)) > 1e-9
        or np.linalg.eigvalsh(ms).min() <= 0
        or np.linalg.eigvalsh(ms).max() > 1 + 1e-9
    ):
        raise ValueError("failed passivity, static response or solver gate")
    done = time.perf_counter()
    if save_head:
        # Only exactly equal signed energies share the same denominator.
        poles, ix = np.unique(model.polarization.energy_ha, return_inverse=True)
        weights = np.bincount(ix, weights=abs(model.polarization.rows[:, h]) ** 2)
        np.savez_compressed(
            save_head,
            energy_ha=poles,
            weight_ha=weights,
            q=q,
            reciprocal=b,
            mesh=n,
            inputs_sha256=inputs["inputs_sha256"],
        )

    return dict(
        mesh=n,
        direction=direction,
        q_bohr_inverse=float(np.linalg.norm(q @ b)),
        **(
            dict(reference_q=EXPERIMENT_Q[direction], reference_peak_approx_eV=19)
            if direction in EXPERIMENT_Q
            else {}
        ),
        fields=len(fields),
        signed_transitions=len(model.polarization.rows),
        source=inputs,
        eps_macro_static=float(1 / ms[h, h].real),
        max_solve_residual=result.max_solve_residual,
        equal_time_head_ha=float(abs(m0[h, h])),
        equal_time_max_ha=float(abs(m0).max()),
        f_sum_relative_to_local=coeff / (4 * np.pi * n_val),
        f_window_over_model=f_window / coeff,
        peak_eV=peak_position(loss),
        head_only_peak_eV=peak_position(bare),
        maximum_eV=OM[np.argmax(loss)],
        loss=loss.tolist(),
        loss_head_only=bare.tolist(),
        wall_s=dict(
            input=built - start,
            vertices=ready - built,
            screening=done - ready,
            total=done - start,
        ),
        max_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mesh", type=int, choices=[7, 14])
    parser.add_argument("direction", choices=TRANSFER)
    parser.add_argument("--save-head", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            report(
                args.root / f"s{args.mesh}", args.mesh, args.direction, args.save_head
            ),
            sort_keys=True,
            allow_nan=False,
        )
    )
