"""Replay Cu L and hBN B K EELS controls on paired core and low losses."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from atomx import constants
from atomx.embedding import elnes_aperture as aperture
from atomx.embedding import elnes_transport, powder_loss
from atomx.lineshapes import profiles
from scripts import excited_cu_transport, tier2_hbn
from scripts import tier2_eels as old
from scripts.excited_cu_score import sha256

ARCHIVE = Path(__file__).resolve().parents[1] / "spectra_tier2/eels/metrics.json"
ARCHIVE_SHA = "36b7a79369f17f074725079714b4b2b9f7b612fbfcf918ccb1c2123ba47cc6e5"
BN_MANIFESTS = {
    3: "c8bcffd8316c03871e1795317b6aa7c07d04c3b7db83c1c90656c4a3c3a96234",
    4: "874961d78acb8bc1982db47c538e985bc77aca4843f7c5382a0a5b557b536553",
    5: "7825910c1ad0fc325d8ae34fa8588194bb3f3d4abc1274af88b6f3c58b529915",
}
POWDER = "d62597737df1ae9a1f3a6322f1dab0a1fa2aef7020bbe27aad51f05ad6d351ba"


def identity(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"changed input {path.name}")


def match(scores, expected):
    for name, row in expected.items():
        for key, value in row.items():
            np.testing.assert_allclose(scores[name][key], value, rtol=0, atol=1e-10)


def improves(candidate, reference):
    return bool(candidate["r"] > reference["r"] and candidate["R"] < reference["R"])


def lorentz_bins(edges, energies, strength, width):
    """Integrate lines with a common FWHM. Include both tails in the mass check."""
    if (
        not np.isfinite(width)
        or width <= 0
        or edges.ndim != 1
        or edges.size < 2
        or not np.isfinite(energies).all()
        or not np.isfinite(strength).all()
        or np.any(strength < 0)
        or not np.all(np.diff(edges) > 0)
        or not np.isfinite(edges).all()
        or energies.ndim != 1
        or energies.shape != strength.shape
    ):
        raise ValueError("invalid grid, strengths or FWHM")
    y = np.zeros(len(edges) - 1)
    left = right = 0.0
    for i in range(0, len(energies), 32):
        section = slice(i, i + 32)
        z = (edges - energies[section, None]) / (width / 2)
        cdf = 0.5 + np.arctan(z) / np.pi
        w = strength[section]
        y += w @ np.diff(cdf, axis=1)
        left += w @ cdf[:, 0]
        right += w @ (1 - cdf[:, -1])
    if not np.isfinite(y).all() or (y < 0).any():
        raise ArithmeticError("invalid line mass")
    np.testing.assert_allclose(
        y.sum() + left + right, strength.sum(), rtol=1e-10, atol=0
    )
    return y, np.array([left, right])


def residual_parts(reference, candidate, before):
    """Resolve full-window R with experimental segment areas as shape weights."""
    y = reference / reference.sum()
    z = candidate / candidate.sum()
    shape = np.zeros_like(z)
    area = np.zeros_like(z)
    for mask in (before, ~before):
        t, p = y[mask].sum(), z[mask].sum()
        if not (t > 0 and p > 0):
            raise ValueError("nonpositive segment area")
        shape[mask] = t * (z[mask] / p - y[mask] / t)
        area[mask] = (p - t) * z[mask] / p
    norm = y @ y
    return dict(
        observed_before=y[before].sum(),
        predicted_before=z[before].sum(),
        terms=dict(
            shape=shape @ shape / norm,
            area=area @ area / norm,
            cross=2 * (shape @ area) / norm,
        ),
    )


def copper(work, frozen):
    source = work / "powder.npz"
    identity(source, POWDER)
    with np.load(source) as archive:
        for key, value in frozen["cu"]["inputs"].items():
            if archive[key].item() != value:
                raise ValueError(f"changed Cu {key}")
    x, observed = old.spectrum(work / "21635.txt", 21635)
    low = old.spectrum(work / "21634.txt", 21634)
    grid, gaussian = old.cu_single(source)
    if grid[0] > 930 - low[0].max() or grid[-1] < 970 - low[0].min():
        raise ValueError("loss grid does not cover full kernel support")
    q, weights, delta, split = excited_cu_transport.read_cu(source)
    edges = np.r_[grid, grid[-1] + 0.1] - 0.05
    lorentz = np.zeros_like(grid)
    overflow = np.zeros(2)
    for edge, width in enumerate((0.5, 3.5)):
        centers = 932.7 + edge * split + delta[edge].ravel()
        s = weights[edge].reshape(len(q), -1)
        w = aperture.convergent_sticks(
            centers, q[1:], s[1:], beam_eV=1e5, convergence_mrad=3, collection_mrad=3
        )
        y, tails = lorentz_bins(edges, centers, w, width)
        lorentz += y
        overflow += tails
    np.testing.assert_allclose(
        gaussian.sum(), lorentz.sum() + overflow.sum(), atol=0, rtol=1e-10
    )
    curves = {}
    outside = {}
    for tag, line in (("gaussian", gaussian), ("lorentz", lorentz)):
        folded, outside[tag] = old.fold(line, low)
        curves[tag] = np.interp(x, grid, folded)
    l2 = 932.7 + split
    scores = {
        key: old.score(x, observed, curves, bounds)
        for key, bounds in (
            ("all", (930, 970)),
            ("before_L2", (930, np.nextafter(l2, -np.inf))),
            ("from_L2", (l2, 970)),
        )
    }
    match(scores["all"], {"gaussian": frozen["cu"]["scores"]["measured"]})
    take = (x >= 930) & (x <= 970)
    parts = {}
    for name, curve in curves.items():
        parts[name] = residual_parts(observed[take], curve[take], x[take] < l2)
        np.testing.assert_allclose(
            sum(parts[name]["terms"].values()),
            scores["all"][name]["R"],
            atol=1e-14,
            rtol=0,
        )
    return dict(
        scores=scores,
        residual_parts=parts,
        split_eV=split,
        powder_sha256=sha256(source),
        lorentz_tails=(overflow / gaussian.sum()).tolist(),
        folded_outside=outside,
        passed=all(
            improves(row["lorentz"], row["gaussian"]) for row in scores.values()
        ),
    )


def hbn_tensor(folder, model, files):
    """Load complex principal permittivities and check independent LOSS output."""
    components = []
    grid = None
    worst = 0.0
    for axis in ("11", "22", "33"):
        paths = []
        for kind in ("EPSILON", "LOSS"):
            (path,) = (folder / kind).glob(f"*BSE-{model}*OC{axis}.OUT")
            files[path.name] = sha256(path)
            paths.append(path)
        energy, re, im, _ = np.loadtxt(paths[0]).T
        g, loss, _ = np.loadtxt(paths[1]).T
        np.testing.assert_array_equal(energy, g)
        if components:
            np.testing.assert_array_equal(energy, grid)
        grid = energy
        eps = re + 1j * im
        value = -(1 / eps).imag
        np.testing.assert_allclose(value, loss, atol=1e-10, rtol=0, equal_nan=False)
        worst = max(worst, np.max(abs(value - loss)))
        components.append(eps)
    np.testing.assert_allclose(components[0], components[1], rtol=0, atol=1e-12)
    return grid, np.stack(components), worst


def accepted(loss, strength, order):
    q = np.array([1e-5, 1.0])
    return aperture.convergent_sticks(
        loss,
        q,
        q[:, None] ** 2 * strength,
        beam_eV=3e5,
        convergence_mrad=0.2,
        collection_mrad=2.55,
        order=order,
    )


def channels(grid, response, x, *, order=2, angular=48):
    """Integrate each 0.5 eV bin after splitting at optical interpolation knots."""
    np.testing.assert_allclose(np.diff(x), 0.5, atol=1e-12, rtol=0)
    if (
        not np.all(np.diff(grid) > 0)
        or grid[0] < x[0] - 0.25
        or grid[-1] > x[-1] + 0.25
    ):
        raise ValueError("invalid or unsupported optical grid")
    edges = np.r_[x - 0.25, x[-1] + 0.25]
    knots = np.union1d(grid, edges[(edges > grid[0]) & (edges < grid[-1])])
    nodes, w = np.polynomial.legendre.leggauss(order)
    h = np.diff(knots) / 2
    loss = (knots[:-1] + (nodes[:, None] + 1) * h).ravel()
    y = accepted(loss, np.interp(loss, grid, response), angular)
    mass = h * (w @ y.reshape(order, -1))
    return np.bincount(
        np.searchsorted(edges, knots[:-1] + h) - 1, weights=mass, minlength=len(x)
    )


def peak(x, y, lower, upper):
    keep = (x >= lower) & (x <= upper)
    return x[keep][np.argmax(y[keep])]


def peaks(x, y):
    positions = [peak(x, y, *bounds) for bounds in ((189, 197), (198, 206))]
    indices = np.searchsorted(x, positions)
    valid = all(y[i - 1] < y[i] > y[i + 1] for i in indices)
    return dict(
        maxima_eV=positions, spacing_eV=positions[1] - positions[0] if valid else None
    )


def hbn(work, folder, mesh, frozen):
    x, raw = old.spectrum(work / "21614.txt", 21614)
    low = old.spectrum(work / "21611.txt", 21611)
    pre = (x >= 150) & (x <= 180)
    slope, intercept = np.polyfit(np.log(x[pre]), np.log(raw[pre]), 1)
    observed = raw - np.exp(intercept + slope * np.log(x))
    anchor = peak(x, observed, 189, 195)
    np.testing.assert_equal(anchor, frozen["hbn4"]["exp_peak"])
    reference = peaks(x, observed)
    files = {name: sha256(folder / name) for name in ("input.xml", "B.xml", "N.xml")}
    rows = {}
    for model in ("IP", "singlet"):
        energy, eps, worst = hbn_tensor(folder, model, files)
        pole = energy[eps[2].imag.argmax()]
        grid = energy + (anchor - pole)
        avg = eps.imag.mean(axis=0)
        strength = np.interp(x, grid, avg, left=0, right=0)
        raw_curves = {
            "origin": accepted(x, strength, 48),
            "bins": channels(grid, avg, x),
            "axis_loss": channels(grid, -(1 / eps).imag.mean(axis=0), x),
        }
        for key, order, angular, mu in (
            ("longitudinal", 2, 48, 32),
            ("dense", 4, 96, 64),
        ):
            density = powder_loss.uniaxial_powder_loss(eps[0], eps[2], order=mu)
            raw_curves[key] = channels(grid, density, x, order=order, angular=angular)
        curves = {key: old.fold(line, low)[0] for key, line in raw_curves.items()}
        dense = curves.pop("dense")
        main = curves["longitudinal"]
        l1 = np.sum(abs(main / main.sum() - dense / dense.sum()))
        if not l1 < 1e-5:
            raise ArithmeticError("failed quadrature check")
        scores = old.score(x, observed, curves, (188, 210))
        if mesh < 5:
            match(scores, {"origin": frozen[f"hbn{mesh}"]["scores"][model]})
        rows[model] = dict(
            z_peak_eV=pole,
            xy_minus_z_eV=energy[eps[0].imag.argmax()] - pole,
            shift_eV=anchor - pole,
            scores=scores,
            peaks={k: peaks(x, y) for k, y in curves.items()},
            refinement_L1=l1,
            max_axis_error=worst,
        )
    manifest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    if manifest != BN_MANIFESTS[mesh]:
        raise ValueError(f"changed hBN inputs or tensors for mesh {mesh}")
    trial = rows["singlet"]["scores"]["longitudinal"]
    beats_old = {k: improves(trial, row["scores"]["origin"]) for k, row in rows.items()}
    spacing = rows["singlet"]["peaks"]["longitudinal"]["spacing_eV"]
    within = spacing is not None and abs(spacing - reference["spacing_eV"]) <= 0.5
    return dict(
        models=rows,
        observed_peaks=reference,
        files=files,
        beats_original=beats_old,
        beats_longitudinal_ip=improves(trial, rows["IP"]["scores"]["longitudinal"]),
        paired=all(beats_old.values()),
        spacing_ok=bool(within),
    )


def run(work, new):
    identity(ARCHIVE, ARCHIVE_SHA)
    frozen = json.loads(ARCHIVE.read_text())
    cu = copper(work, frozen)
    bn = {
        str(m): hbn(work, work / "bn" / str(m) if m < 5 else new, m, frozen)
        for m in (3, 4, 5)
    }
    change = abs(
        bn["5"]["models"]["singlet"]["z_peak_eV"]
        - bn["4"]["models"]["singlet"]["z_peak_eV"]
    )
    return dict(
        sources={
            f.name: sha256(f)
            for f in [
                ARCHIVE,
                Path(__file__),
                *[
                    Path(m.__file__)
                    for m in (
                        old,
                        tier2_hbn,
                        constants,
                        profiles,
                        excited_cu_transport,
                        aperture,
                        elnes_transport,
                        powder_loss,
                    )
                ],
            ]
        },
        experiment_sha256=old.DIGEST,
        cu=cu,
        hbn=bn,
        layer_peak_change_eV=change,
        hbn_passed=bool(
            change <= 0.5
            and all(bn[m]["paired"] and bn[m]["spacing_ok"] for m in ("4", "5"))
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("mesh5", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.work, args.mesh5), indent=2, allow_nan=False))
