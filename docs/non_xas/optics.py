"""Cubic Si optical benchmark using all tabulated Aspnes–Studna samples."""

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np

from atomx.embedding import band_optics as bo

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "si.npz"
CUTOFFS = (100, 150)
ETA = 0.01
SOURCE = "https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/master/database/data/main/Si/nk/Aspnes.yml"
DOI = "10.1103/PhysRevB.27.985"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(root, cutoff, mesh=4):
    run = root / ("si_pw" if cutoff == 100 else "si_pw150")
    if mesh != 4:
        run = root / f"ab{mesh}"
    out = run / "OUT.ABACUS"
    if (run / "KPT").read_text().split() != [
        "K_POINTS",
        "0",
        "Gamma",
        *[str(mesh)] * 3,
        "0",
        "0",
        "0",
    ]:
        raise ValueError("unexpected sampling")
    if "SCF IS CONVERGED" not in (out / "running_scf.log").read_text():
        raise ValueError("unconverged SCF")
    nk = {4: 8, 8: 29, 12: 72}[mesh]
    pattern = r"UNIFORM GRID DIM\s*:\s*(\d+)\s*\*\s*(\d+)\s*\*\s*(\d+)"
    fft_n = np.array(re.search(pattern, (run / "run.log").read_text()).groups(), int)
    text = (run / "STRU").read_text()
    scale = float(text.split("LATTICE_CONSTANT")[1].split()[0])
    volume = bo.cell_volume(
        scale
        * np.array(text.split("LATTICE_VECTORS")[1].split()[:9], float).reshape(3, 3)
    )
    eig_ev, occ = bo.read_eig_occ(out / "eig_occ.txt")
    nbands = 32 if cutoff == 100 else 40
    if (
        eig_ev.shape != (nk, nbands)
        or np.any(occ[:, 4:])
        or not np.all(occ[:, :4] == occ[:, 0:1])
    ):
        raise ValueError("not the reviewed spin-degenerate Si manifold")
    # Exact multiplicities, without 4-decimal KPT.info truncation.
    wk = occ[:, 0] / 2
    counts = mesh**3 * wk
    if (
        np.any(wk <= 0)
        or not np.allclose(counts, np.rint(counts), rtol=0, atol=1e-10)
        or not np.isclose(wk.sum(), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("non-integral star or partial occupation")
    if mesh == 4 and not np.array_equal(64 * wk, [1, 8, 4, 6, 24, 12, 3, 6]):
        raise ValueError("wrong irreducible star weights")
    paths = [run / k for k in ("INPUT", "KPT", "STRU", "Si.UPF", "run.log")] + [
        out / "eig_occ.txt"
    ]
    eig = eig_ev / bo.EV_PER_HA
    de = eig[:, 4:, None] - eig[:, None, :4]
    if np.min(de) <= ETA:
        raise ValueError("unresolved gap")
    vels = []
    for i in range(nk):
        p = out / f"wfk{i + 1}_pw.dat"
        paths.append(p)
        w = bo.read_wavefunc(p)
        if (w["ikstot"], w["nkstot"], w["nbands"], w["ecut"]) != (
            i,
            nk,
            nbands,
            cutoff,
        ):
            raise ValueError("inconsistent k, basis or energy cutoff")
        _, g = bo.signed_g(w["gidx"], fft_n, w["rec"], w["tpiba"])
        gk = g + w["k"] * w["tpiba"]
        c = w["bands"]
        vels.append(bo.velocity_matrix(c[4:], c[:4], gk))
    strengths = (
        2 * wk[:, None, None, None] * abs(np.array(vels)) ** 2 / de[:, :, :, None] ** 2
    )
    raw = {str(path.relative_to(root)): digest(path) for path in paths}
    return (
        volume,
        de.ravel(),
        strengths.reshape(-1, 3),
        raw,
        (eig, 2.0 * (occ > 0), wk, vels),
    )


def export(root, ref, table, archive):
    """Retain only the oscillator inputs and same-window reference samples."""
    w, real, imag = np.loadtxt(ref, skiprows=1).T
    nk = np.loadtxt(table, skiprows=13)
    x = coordinates(nk)
    if (
        w[0] != 0.0
        or len(w) != 400
        or not np.all(np.diff(w) > 0)
        or x.min() < w[0]
        or x.max() > w[-1]
    ):
        raise ValueError("invalid reference grid")
    raw = {"EPSILON_11.OUT": digest(ref), "Aspnes.yml": digest(table)}
    record = dict(omega=w, nk=nk, exciting=np.interp(x, w, real + 1j * imag))
    for cutoff in CUTOFFS:
        vol, de, s, files, ab = inputs(root, cutoff)
        raw.update(files)
        if "volume" in record and vol != record["volume"]:
            raise ValueError("cell changed")
        record["volume"] = vol
        record[f"de{cutoff}"] = de
        record[f"weights{cutoff}"] = s
        eps = bo.ip_epsilon2(*ab, np.array([1.0, 0.0, 0.0]), w, ETA, vol, de_floor=ETA)
        np.testing.assert_allclose(
            eps, legacy(de, s[:, 0], w, vol).imag, rtol=2e-14, atol=1e-14
        )
    np.savez_compressed(archive, **record, sources=json.dumps(raw, sort_keys=True))


def coordinates(nk):
    if (
        nk.shape != (46, 3)
        or not np.isfinite(nk).all()
        or np.any(nk <= 0)
        or np.any(np.diff(nk[:, 0]) <= 0)
    ):
        raise ValueError("incomplete nk panel")
    return 1.2398419843320026 / nk[:, 0] / bo.EV_PER_HA


def legacy(de, s, w, vol):
    eps2 = (4 * np.pi / vol) * ((ETA / ((de[None, :] - w[:, None]) ** 2 + ETA**2)) @ s)
    return bo.kramers_kronig(eps2, w) + 1j * eps2


def direct(de, s, w, vol):
    z = w[:, None] + 1j * ETA
    return 1 + (4 * np.pi / vol) * ((1 / (de - z) + 1 / (de + z)) @ s)


def paired(de, s, w, vol):
    return bo.causal_dielectric(de, s, w, ETA, vol)


def check(de, s, w, vol):
    eps = paired(de, s, w, vol)
    np.testing.assert_allclose(eps, direct(de, s, w, vol), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        eps, paired(de, s, -w, vol).conj(), rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        eps.imag,
        legacy(de, s, w, vol).imag - legacy(de, s, -w, vol).imag,
        rtol=1e-13,
        atol=1e-13,
    )
    if eps[0].imag != 0 or np.any(eps.imag < 0):
        raise ValueError("unphysical static or absorptive response")
    return eps


def benchmark(args):
    # One warm, same-Hamiltonian contraction per timed call, 2 x ABBA.
    methods = {"A": direct, "B": paired}
    check(*args)
    loads = [os.getloadavg()[0]]
    samples = []
    for method in "ABBA" * 2:
        cpu = time.process_time()
        t = time.perf_counter()
        methods[method](*args)
        dt = time.perf_counter() - t
        samples.append(
            dict(method=method, wall_s=dt, cpu_ratio=(time.process_time() - cpu) / dt)
        )
    loads.append(os.getloadavg()[0])
    speed = [
        samples[a]["wall_s"] / samples[b]["wall_s"]
        for a, b in ((0, 1), (3, 2), (4, 5), (7, 6))
    ]
    valid = bool(max(loads) <= 8 and min(t["cpu_ratio"] for t in samples) >= 0.85)
    return dict(
        loads=loads,
        samples=samples,
        speed=speed,
        valid=valid,
        passed=bool(valid and min(speed) > 1 and np.median(speed) >= 1.2),
    )


def score(pred, ref):
    metrics = {}
    for attr in ("real", "imag"):
        a, b = getattr(pred, attr), getattr(ref, attr)
        metrics[attr] = dict(
            R=np.sum((a - b) ** 2) / np.sum(b**2),
            MAE=np.abs(a - b).mean(),
            r=np.corrcoef(a, b)[0, 1],
        )
    return metrics


def report(archive=ARCHIVE, timing=False):
    rows = {}
    data = dict(np.load(archive, allow_pickle=False))
    nk, w = data["nk"], data["omega"]
    exp = (nk[:, 1] + 1j * nk[:, 2]) ** 2
    x = coordinates(nk)
    if x.max() > w[-1] or x.min() < w[0] or not np.all(np.diff(w) > 0):
        raise ValueError("extrapolation forbidden")
    vol = float(data["volume"])
    result = dict(
        doi=DOI,
        url=SOURCE,
        input_sha256=digest(archive),
        raw=json.loads(str(data["sources"])),
        samples=len(exp),
        sources={p.name: digest(p) for p in [Path(__file__), Path(bo.__file__)]},
        eta_Ha=ETA,
        volume_bohr3=vol,
        exciting=score(data["exciting"], exp),
    )
    for cutoff in CUTOFFS:
        de, s = data[f"de{cutoff}"], data[f"weights{cutoff}"]
        args = (de, s.mean(axis=1), w, vol)
        traced = check(*args)
        if timing and cutoff == 100:
            result["timing"] = benchmark(args)
        rows[str(cutoff)] = {
            name: score(np.interp(x, w, func), exp)
            for name, func in (
                ("positive_x", legacy(de, s[:, 0], w, vol)),
                ("causal_x", check(de, s[:, 0], w, vol)),
                ("causal_trace", traced),
            )
        }
    result["runs"] = rows
    for model in ("positive_x", "exciting"):
        result["beats_" + model] = all(
            bool(
                r["causal_trace"][a][k]
                < (result["exciting"] if model == "exciting" else r[model])[a][k]
            )
            for r in rows.values()
            for a in ("real", "imag")
            for k in ("R", "MAE")
        )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--export", type=Path, nargs=3, metavar=("ROOT", "EPSILON", "ASPNES")
    )
    ap.add_argument("--archive", type=Path, default=ARCHIVE)
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    if a.export:
        export(*a.export, a.archive)
    result = report(a.archive, a.timing)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for key in ("exciting", "runs", "timing"):
        print(result.get(key))
