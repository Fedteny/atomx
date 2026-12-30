"""Frozen Ni K-edge pole losses and lifetime in a static NiO cluster."""

import argparse
import json
from pathlib import Path

import numpy as np

from atomx.constants import HARTREE_EV
from atomx.scattering import closed_paths, electron_gas, real_space, reciprocal
from scripts import tier2_nio_atomx as ax
from scripts import tier2_nio_exafs as nio
from scripts.cu_k_fields import digest

ROOT = Path(__file__).resolve().parents[1]
BASE = ax.FROZEN.parent / "atomx"
ARCHIVE = "440c766a78441bb1925686c433719cdc7b158f0966da1b8215fdf3a0d64aec85"
WIDTH_EV = 1.576  # Ni K FWHM recorded in docs/spectra_tier2/exafs/nio/README.md
MODELS = ("elastic", "lifetime", "loss", "dynamic")


def snapshot():
    package = Path(real_space.__file__).resolve().parents[1]
    files = [
        Path(__file__).resolve(),
        Path(nio.__file__),
        Path(ax.__file__),
        ROOT / "scripts/cu_k_fields.py",
        Path(real_space.__file__),
        Path(reciprocal.__file__),
        Path(electron_gas.__file__),
        Path(closed_paths.__file__),
        package / "constants.py",
        package / "numerics/shooting/dirac_continuum.py",
        package / "angular/spinor_harmonics.py",
        package / "angular/wigner.py",
        BASE.parent / "loss/protocol.md",
        BASE.parent / "loss/path_protocol.md",
        ax.FROZEN,
        BASE / "radial.csv",
        BASE / "report.json",
        BASE / "prediction.csv",
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def inputs():
    if digest(BASE / "report.json") != ARCHIVE:
        raise ValueError("NiO ground state changed")
    record = json.loads((BASE / "report.json").read_text())
    for name in ("radial.csv", "prediction.csv"):
        if digest(BASE / name) != record["sha256"][name]:
            raise ValueError("inconsistent ground-state files")
    checks = record["checks"]
    z, r, v = np.loadtxt(BASE / "radial.csv", delimiter=",", skiprows=1).T
    atoms = [(n, r[z == n], v[z == n]) for n in (28, 8)]
    radii = np.array([x[-1] for _, x, _ in atoms])
    volume = (4.17 / ax.BOHR) ** 3 / 4 - 4 * np.pi / 3 * sum(radii**3)
    charge = checks["total_core_valence"][0] - sum(checks["charges"])
    if not checks["passed_numerics"] or volume <= 0 or charge <= 0:
        raise ValueError("invalid interstitial or static calculation")
    return atoms, dict(
        volume_bohr3=volume,
        charge_e=charge,
        kf_au=(3 * np.pi**2 * charge / volume) ** (1 / 3),
        width_eV=WIDTH_EV,
        ef_Ha=checks["ef_Ha"],
        zero_Ha=checks["zero_Ha"],
    )


def propagation(k, info):
    """Atomic momenta, self-energy in Ha and leg amplitude exponents in Å⁻¹."""
    kf = info["kf_au"]
    q = k * ax.BOHR
    values = electron_gas.on_shell_self_energy(np.r_[kf, np.hypot(kf, q)], kf)
    delta = values[1:] - values[0]
    p0 = np.sqrt(q**2 + 2 * (info["ef_Ha"] - info["zero_Ha"]))
    p = np.sqrt(p0**2 - 2 * delta.real)
    if not np.all(p > 0) or not np.all(delta.imag <= 0):
        raise ArithmeticError("nonpropagating or active medium")
    half = info["width_eV"] / (2 * HARTREE_EV)
    total = half - delta.imag
    rates = dict(
        elastic=np.zeros_like(p0),
        lifetime=half / (p0 * ax.BOHR),
        loss=total / (p0 * ax.BOHR),
        dynamic=total / (p * ax.BOHR),
    )
    return p0, p, delta, rates


def factor(rate):
    return lambda k, r: np.exp(-rate[:, None] * r)


def path_window(xyz, types, p, d, rates):
    """Match FEFF10's path extent. Include outer pairs only in the single check."""
    paths = list(closed_paths._classes(xyz, types, 11.0))
    outer = [
        (path, count)
        for path, count in closed_paths._classes(xyz, types, 12.0, max_legs=2)
        if 2 * np.linalg.norm(xyz[path[1]]) > 11
    ]
    vertices, multiplicities = zip(*(paths + outer), strict=True)
    counts = np.zeros(3, dtype=int)
    for v, count in paths:
        counts[len(v) - 2] += count
    np.testing.assert_array_equal(counts, [80, 786, 1722])
    lengths = np.array(
        [np.linalg.norm(xyz[np.roll(v, -1)] - xyz[v], axis=1).sum() for v in vertices]
    )
    pairs = np.array([len(v) == 2 for v in vertices])
    # The general Cu path driver includes Debye motion. Only the undamped
    # amplitude kernel is appropriate for the static Ni/O phase table.
    _, reps = np.unique(types, return_index=True)
    amplitude = closed_paths._amplitudes(
        xyz, vertices, types, p, d[:, reps], d[:, 0, 1]
    )
    amplitude *= np.asarray(multiplicities)[:, None]
    spectra = {}
    for key, rate in rates.items():
        chi = amplitude * np.exp(-lengths[:, None] * rate)
        spectra[key] = chi[: len(paths)].sum(0), chi[pairs].sum(0)
    return spectra


def solve(atoms, info, p, rates):
    xyz, types = nio.geometry()
    phase, errors = [], []
    for z, r, v in atoms:
        scalar, spin = ax.phases(p, r, v, z, info["zero_Ha"], 2000)
        _, fine = ax.phases(p[ax.PROBE], r, v, z, info["zero_Ha"], 4000)
        errors.append(float(np.max(abs(np.sin(spin[ax.PROBE] - fine)))))
        phase.append(scalar)
    d = np.stack(phase, axis=1)[:, (types == 2).astype(int)]

    def series(idx, lmax):
        wave = p[idx] / ax.BOHR
        phases = d[idx, :, : lmax + 1]
        decay = {key: rate[idx] for key, rate in rates.items()}
        result = reciprocal.cubic_k_edge_series(
            xyz,
            wave,
            phases,
            leg_factors=[factor(rate) for rate in decay.values()],
        )
        return result, path_window(xyz, types, wave, phases, decay)

    results, paths = series(slice(None), 12)
    higher, high_paths = series(ax.PROBE, 14)
    for key, low, high in zip(rates, results, higher, strict=True):
        change = high.full - low.full[ax.PROBE]
        finite, pairs = paths[key]
        window_change = high_paths[key][0] - finite[ax.PROBE]
        pair_error = float(np.max(abs(pairs - low.single)))
        check = dict(
            phase_errors=errors,
            l14_minus_l12=change.tolist(),
            window_l14_minus_l12=window_change.tolist(),
            pair_error=pair_error,
            channels=[low.channels, high.channels],
            residual=float(max(low.residual.max(), high.residual.max())),
        )
        if key == "dynamic":
            direct = real_space.k_edge_chi(
                xyz,
                p[ax.PROBE] / ax.BOHR,
                d[ax.PROBE, :, :13],
                cubic=True,
                leg_factor=factor(rates[key][ax.PROBE]),
            )
            diff = np.max(abs(direct.full - low.full[ax.PROBE]))
            check.update(
                direct_error=float(diff), direct_residual=float(direct.residual.max())
            )
        check["passed"] = bool(
            max(errors) < 0.001
            and np.max(abs(change)) < 0.005
            and np.max(abs(window_change)) < 0.005
            and pair_error <= 1e-9
            and max(
                check["residual"],
                check.get("direct_error", 0),
                check.get("direct_residual", 0),
            )
            <= 1e-9
        )
        yield key, low, finite, check


def predict():
    atoms, info = inputs()
    p0, p, delta, rates = propagation(nio.GRID, info)
    kf = info["kf_au"]
    momenta = np.hypot(kf, nio.GRID * ax.BOHR)
    exchange = np.array([electron_gas._exchange(q, kf) for q in momenta])
    exchange -= electron_gas._exchange(kf, kf)
    data = dict(
        k_Ainv=nio.GRID,
        p0_Ainv=p0 / ax.BOHR,
        p_Ainv=p / ax.BOHR,
        re_delta_Ha=delta.real,
        im_delta_Ha=delta.imag,
        exchange_delta_Ha=exchange,
        re_correlation_delta_Ha=delta.real - exchange,
    )
    checks = {}
    for momentum, labels in [(p0, MODELS[:3]), (p, MODELS[3:])]:
        for key, result, finite, check in solve(
            atoms, info, momentum, {x: rates[x] for x in labels}
        ):
            print(key, check, flush=True)
            checks[key] = check
            data[key + "_rate_Ainv"] = rates[key]
            data[key + "_single"] = result.single
            data[key + "_full"] = result.full
            data[key + "_window"] = finite
    k, reference, single, full, _ = np.loadtxt(
        BASE / "prediction.csv", delimiter=",", skiprows=1
    ).T
    np.testing.assert_array_equal(k, nio.GRID)
    np.testing.assert_allclose(data["p0_Ainv"], reference, atol=1e-12, rtol=0)
    for key, prev in [("elastic_single", single), ("elastic_full", full)]:
        np.testing.assert_allclose(data[key], prev, atol=1e-9, rtol=0)
        np.testing.assert_array_equal(np.sign(data[key]), np.sign(prev))
        checks["elastic"][key + "_error"] = float(np.max(abs(data[key] - prev)))
    return data, info, checks


def evaluate(path):
    if digest(ax.FROZEN) != ax.HASH:
        raise ValueError("NiO fixture changed")
    k, feff, *targets = np.loadtxt(ax.FROZEN, delimiter=",", skiprows=1).T
    table = np.genfromtxt(path, names=True, delimiter=",")
    np.testing.assert_array_equal(k, nio.GRID)
    np.testing.assert_array_equal(table["k_Ainv"], k)
    curves = {
        label + "_" + order: table[label + "_" + order]
        for label in MODELS
        for order in ("single", "full", "window")
    }
    curves["feff10"] = feff
    scores = {}
    for key, y in curves.items():
        brackets, signs = nio.crossings(k, y)
        scores[key] = dict(
            main_crossings_Ainv=brackets.tolist(), sign_after=signs.astype(int).tolist()
        )
        for window, start in (("main", 0), ("common", 4)):
            scores[key][window] = {
                str(t): nio.score(k[start:], y[start:], target[start:])
                for t, target in zip(nio.TEMPERATURES, targets, strict=True)
            }
    return scores


def run(output):
    before = snapshot()
    data, info, checks = predict()
    if before != snapshot():
        raise RuntimeError("source or input changed during prediction")
    output.mkdir()
    csv = output / "prediction.csv"
    np.savetxt(
        csv,
        np.column_stack(list(data.values())),
        delimiter=",",
        fmt="%.17g",
        header=",".join(data),
        comments="",
    )
    scores = evaluate(csv)
    report = dict(
        sha256=before,
        prediction_sha256=digest(csv),
        model=info,
        probe_k_Ainv=nio.GRID[ax.PROBE].tolist(),
        checks=checks,
        scores=scores,
    )
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for key, score in scores.items():
        print(key, score["main"]["300"])
    if not all(entry["passed"] for entry in checks.values()):
        raise ArithmeticError("unconverged NiO prediction")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
