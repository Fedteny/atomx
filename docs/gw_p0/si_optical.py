"""Independent optical-limit diagnostic for the Si NC valence calculation."""

import argparse
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from atomx.methods.finite_q import BlochBlock
from docs.gw_dyson.q_si import EV
from docs.gw_p0 import si, si_fresh, si_projector
from docs.non_xas import mesh
from docs.non_xas import optics as op


def _legacy(folder, n):
    archive = np.load(mesh.ARCHIVE, allow_pickle=False)
    hashes = json.loads(str(archive["sources"]))
    reviewed = {k: v for k, v in hashes.items() if k.startswith(f"ab{n}/")}
    if (
        not reviewed
        or any(op.digest(folder.parent / k) != v for k, v in reviewed.items())
        or folder.name != f"ab{n}"
    ):
        raise ValueError("changed historical Si inputs")
    w = op.bo.read_wavefunc(folder / "OUT.ABACUS/wfk1_pw.dat")
    return w["rec"] * w["tpiba"], dict(
        archive=op.digest(mesh.ARCHIVE), files=len(reviewed)
    )


def run(folder, n):
    start = time.perf_counter()
    cpu = time.process_time()
    load = os.getloadavg()[0]
    legacy = n in (8, 12)
    if legacy:
        b, meta = _legacy(folder, n)
    else:
        b, _, _, meta = si_fresh.dataset(folder, n)
    out = folder / "OUT.ABACUS"
    kb = si_projector.read(folder / "Si.UPF")
    e, occ = op.bo.read_eig_occ(out / "eig_occ.txt")
    e -= e[:, :4].max()
    vol = (2 * np.pi) ** 3 / abs(np.linalg.det(b))
    gaps = (e[:, 4:, None] - e[:, None, :4]) / EV
    moment = np.zeros(2)
    velocity = []
    for i in range(len(e)):
        w = op.bo.read_wavefunc(out / f"wfk{i + 1}_pw.dat")
        g, cart = op.bo.signed_g(w["gidx"], (48,) * 3, w["rec"], w["tpiba"])
        c = w["bands"]
        block = BlochBlock(
            w["k"] @ np.linalg.inv(w["rec"]), e[i] / EV, g, c[:, None, :]
        )
        # band_optics returns i*p. Convert to the velocity before coherent addition.
        v = op.bo.velocity_matrix(c[4:], c[:4], cart + w["k"] * w["tpiba"]) / 1j
        velocity.append([v, v + kb.velocity(block, b)])
        base = kb.expectation(block, b, np.zeros(3))
        for j, step in enumerate((1e-3, 5e-4)):
            for x in step * np.eye(3):
                dv = (
                    kb.expectation(block, b, x)
                    + kb.expectation(block, b, -x)
                    - 2 * base
                )
                moment[j] += occ[i, 0] * dv / (8 * 3 * step**2)
    data = np.load(op.ARCHIVE, allow_pickle=False)
    nk = data["nk"]
    obs = (nk[:, 1] + 1j * nk[:, 2]) ** 2
    x = op.coordinates(nk)
    omega = data["omega"]
    ref = -trapezoid(x * obs.imag, x)
    results = []
    for tag, v in zip(("bare", "kb"), np.asarray(velocity).swapaxes(0, 1), strict=True):
        strengths = occ[:, 0, None, None] * np.mean(abs(v) ** 2, axis=3) / gaps**2
        for cut in (None,) if legacy else si.CUTS:
            mask = (
                np.ones_like(gaps, dtype=bool)
                if legacy
                else np.broadcast_to((e[:, 4:, None] < cut), gaps.shape)
            )
            d, s = gaps[mask], strengths[mask]
            eps = op.paired(d, s, omega, vol)
            pred = np.interp(x, omega, eps)
            results.append(
                dict(
                    cut_eV=cut,
                    operator=tag,
                    ratio_to_local=(2 * d @ s) / 8,
                    window_ratio=-trapezoid(x * pred.imag, x) / ref,
                    score=op.score(pred, obs),
                    maximum_eV=x[pred.imag.argmax()] * EV,
                    real=pred.real.tolist(),
                    imag=pred.imag.tolist(),
                )
            )
    return dict(
        mesh=n,
        source=meta,
        nonlocal_ratio=moment.tolist(),
        results=results,
        seconds=time.perf_counter() - start,
        cpu=time.process_time() - cpu,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        loads=[load, os.getloadavg()[0]],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("mesh", type=int, choices=[7, 8, 12, 14])
    args = p.parse_args()
    print(json.dumps(run(args.folder, args.mesh), allow_nan=False))
