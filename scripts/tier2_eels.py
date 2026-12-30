"""Compare paired measured low- and core-loss spectra with Cu LAPW and hBN BSE."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from atomx.embedding import elnes_aperture as aperture
from atomx.embedding import elnes_transport
from atomx.lineshapes.profiles import gaussian_fwhm
from scripts.excited_cu_score import sha256
from scripts.excited_cu_transport import read_cu

DIGEST = {
    21634: "63cf0e8e6d5fb3850b0b0c2639b109ab9ee1900493076609682dc5da5fa0e684",
    21635: "6abef418d8c53f4b71e26c1bdbb8d0c5ac63d77fa7c2911c58cdfb86095d9fff",
    21611: "94084d257508735ee9bfb2338628dbcc191225d885a633f3e606fcbeaf7e7736",
    21614: "27e5898add81ae9036010ef2eeb3987fd2394cb037e0f7f52cc791100a95f12e",
}


def spectrum(path, record):
    if sha256(path) != DIGEST[record]:
        raise ValueError(f"wrong EELS DB file {record}")
    x, y = np.loadtxt(path, delimiter=",").T
    step = 0.1 if record in (21634, 21635) else 0.5
    # EMSA stores the BN low-loss abscissa at finite precision
    # (-61.49999 to 449.9999). Verify every channel against the
    # nominal 0.5/0.1 eV grid, retaining the recorded bin masses.
    channel = np.rint(x / step).astype(int)
    np.testing.assert_array_equal(channel, channel[0] + np.arange(len(x)))
    return np.round(channel * step, 1), y


def fold(single, low):
    x, p = low
    zero = int(p.argmax())
    if abs(x[zero]) > 1e-5:
        raise ValueError("zero loss not calibrated")
    y, left, right = aperture.measured_low_loss(single, p.clip(min=0), zero_index=zero)
    np.testing.assert_allclose(single.sum(), y.sum() + left + right, atol=0, rtol=1e-12)
    return y, (left + right) / single.sum()


def score(x, exp, curves, bounds):
    take = (x >= bounds[0]) & (x <= bounds[1])

    def norm(y):
        z = y[take]
        if not np.isfinite(z).all() or z.sum() <= 0 or not np.ptp(z) > 0:
            raise ValueError("invalid spectrum")
        return z / z.sum()

    ref = norm(exp)
    return {
        key: dict(
            r=np.corrcoef(ref, norm(v))[0, 1],
            R=np.sum((ref - norm(v)) ** 2) / np.sum(ref**2),
        )
        for key, v in curves.items()
    }


def cu_single(source, *, order=48, dipole=False, convergence=3, coarse=False):
    q, w, delta, split = read_cu(source)
    grid = np.arange(8000, 11501) / 10
    y = np.zeros_like(grid)
    # Integrate Gaussian bin masses. Every finite-q stick keeps its own loss.
    for j, width in enumerate((0.5, 3.5)):
        centers = 932.7 + j * split + delta[j].ravel()
        s = w[j].reshape(len(q), -1)
        ok = np.any(s > 0, axis=0)
        centers, s = centers[ok], s[:, ok]
        table = q[1:, None] ** 2 * s[0] if dipole else s[1:]
        keep = np.ones(len(q) - 1, dtype=bool)
        if coarse == "archive":
            keep = np.isin(q[1:], [0.001, 0.25, 1.0])
        elif coarse:
            keep[1::2] = False
        sticks = aperture.convergent_sticks(
            centers,
            q[1:][keep],
            table[keep],
            beam_eV=1e5,
            convergence_mrad=convergence,
            collection_mrad=3,
            order=order,
        )
        edges = np.r_[grid, grid[-1] + 0.1] - 0.05
        for i in range(0, len(sticks), 32):
            c = slice(i, i + 32)
            cdf = ndtr((edges - centers[c, None]) * gaussian_fwhm(1) / width)
            y += sticks[c] @ np.diff(cdf, axis=1)
    return grid, y


def copper(work, archive):
    source = work / "powder.npz"
    with np.load(source) as p:
        if p["archive"] != sha256(archive) or p["powder"] != sha256(
            Path(aperture.__file__)
        ):
            raise ValueError("wrong Cu powder source")
        inputs = {
            k: p[k].item()
            for k in ("archive", "inputs", "core", "lapw", "code", "powder")
        }
    x, exp = spectrum(work / "21635.txt", 21635)
    ll = spectrum(work / "21634.txt", 21634)
    g, s = cu_single(source)
    curves = {"single": s}
    stats = {"inputs": inputs}
    for key, path, opts in [
        ("fine_angle", source, {"order": 96}),
        ("coarse_q", source, {"coarse": True}),
        ("six_axes", archive, {}),
        ("parallel", source, {"convergence": 0}),
        ("dipole", source, {"dipole": True}),
    ]:
        v = cu_single(path, **opts)[1]
        stats[key + "_relative_L1"] = abs(v - s).sum() / s.sum()
        if key not in ("fine_angle", "coarse_q"):
            curves[key] = v
    if stats["fine_angle_relative_L1"] >= 1e-5 or stats["coarse_q_relative_L1"] >= 1e-4:
        raise ArithmeticError(stats)
    curves["measured"], stats["outside"] = fold(s, ll)
    negative = ll[1][ll[0] <= 0]
    mirror = np.r_[negative, negative[-2::-1]]
    curves["zero_only"] = aperture.measured_low_loss(
        s, mirror, zero_index=len(negative) - 1
    )[0]
    old_grid = cu_single(source, coarse="archive")[1]
    stats["orientation_only_relative_L1"] = (
        abs(curves["six_axes"] - old_grid).sum() / old_grid.sum()
    )
    for key in ("six_axes", "parallel", "dipole"):
        curves[key + "_measured"] = fold(curves[key], ll)[0]
    curves = {key: np.interp(x, g, v) for key, v in curves.items()}
    stats["scores"] = score(x, exp, curves, (930, 970))
    r = {k: v["R"] for k, v in stats["scores"].items()}
    stats["zero_fraction"] = (r["single"] - r["zero_only"]) / (
        r["single"] - r["measured"]
    )
    return stats, dict(x=x, obs=exp, **curves)


def read_eps(path, key):
    g = None
    cols = []
    for axis in ("11", "22", "33"):
        (f,) = list((path / "EPSILON").glob(f"*BSE-{key}*OC{axis}.OUT"))
        x, _, v, _ = np.loadtxt(f).T
        if cols:
            np.testing.assert_array_equal(g, x)
        g = x
        cols.append(v)
    if (
        len(g) != 1401
        or np.min(cols) < 0
        or not np.isfinite(cols).all()
        or not np.all(np.diff(g) > 0)
    ):
        raise ValueError("invalid optical tensor")
    return g, np.array(cols)


def boron(work, mesh):
    folder = work / "bn" / str(mesh)
    x, raw = spectrum(work / "21614.txt", 21614)
    ll = spectrum(work / "21611.txt", 21611)
    pre = (x >= 150) & (x <= 180)
    slope, intercept = np.polyfit(np.log(x[pre]), np.log(raw[pre]), 1)
    obs = raw - np.exp(intercept + slope * np.log(x))
    peak = (x >= 189) & (x <= 195)
    anchor = x[peak][obs[peak].argmax()]
    stats = dict(
        exp_peak=anchor,
        bg_exponent=-slope,
        files={
            f.name: sha256(f)
            for f in [
                folder / "input.xml",
                folder / "B.xml",
                folder / "N.xml",
                folder / "INFO.OUT",
                folder / "INFOXS.OUT",
                *sorted((folder / "EPSILON").glob("*OUT")),
            ]
        },
    )
    # Powder mean of the core-only absorption tensor in the dipole limit.
    # ε2 is proportional to S/q² in this approximation. Omit 1/|ε|².
    curves = {}
    raw_data = {}
    for key in ("IP", "singlet"):
        g, d = read_eps(folder, key)
        pole = g[d[2].argmax()]
        near = abs(g - pole) <= 1
        avg = d.mean(0)
        raw_data.update({key: d, "energy": g})
        shift = anchor - pole
        strength = np.interp(x, g + shift, avg, left=0, right=0)
        mask = strength > 0
        q = np.array([0.00001, 1.0])
        single = np.zeros_like(x)
        single[mask] = aperture.convergent_sticks(
            x[mask],
            q,
            q[:, None] ** 2 * strength[mask],
            beam_eV=3e5,
            convergence_mrad=0.2,
            collection_mrad=2.55,
        )
        curves[key], outside = fold(single, ll)
        stats[key] = dict(
            z_peak=pole,
            shift=shift,
            xy_peak=g[d[:2].sum(0).argmax()],
            anisotropy=2 * d[2, near].sum() / d[:2, near].sum(),
            outside=outside,
        )
    stats["redshift"] = stats["IP"]["z_peak"] - stats["singlet"]["z_peak"]
    stats["scores"] = score(x, obs, curves, (188, 210))
    return stats, dict(x=x, obs=obs, **curves), raw_data


def run(work, archive, out):
    out.mkdir(parents=True, exist_ok=True)
    cu, c = copper(work, archive)
    coarse, _, _ = boron(work, 3)
    bn, b, eps = boron(work, 4)

    def better(scores, first, second):
        return bool(
            scores[first]["r"] > scores[second]["r"]
            and scores[first]["R"] < scores[second]["R"]
        )

    meta = dict(
        cu=cu,
        hbn3=coarse,
        hbn4=bn,
        experiment_sha256=DIGEST,
        cu_improved=better(cu["scores"], "measured", "single"),
        hbn_improved=better(bn["scores"], "singlet", "IP"),
        hbn_peak_change=abs(bn["singlet"]["z_peak"] - coarse["singlet"]["z_peak"]),
        source={
            f.name: sha256(f)
            for f in (
                Path(__file__),
                Path(elnes_transport.__file__),
                Path(aperture.__file__),
                Path(__file__).with_name("tier2_hbn.py"),
            )
        },
    )
    (out / "metrics.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n"
    )
    # Save theoretical traces only. Experimental data are read locally.
    for name, series in [("cu", c), ("bn", b)]:
        fields = [k for k in series if k != "obs"]
        np.savetxt(
            out / (name + ".csv"),
            np.column_stack([series[k] for k in fields]),
            delimiter=",",
            header=",".join(fields),
            comments="",
        )
    np.savetxt(
        out / "hbn_tensor.csv",
        np.column_stack([eps["energy"], eps["IP"].T, eps["singlet"].T]),
        delimiter=",",
        header="energy_eV,ip_x,ip_y,ip_z,bse_x,bse_y,bse_z",
        comments="",
    )
    print(cu["scores"], bn["scores"], meta["hbn_peak_change"])
    return meta, c, b


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "archive", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.work, args.archive, args.out)
