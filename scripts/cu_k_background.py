"""Frozen single-site Cu K dipole background for a point-hole loss diagnostic."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from atomx import constants
from atomx.angular import coefficients
from atomx.numerics.shooting import (
    dirac_bound,
    dirac_continuum,
    dirac_coulomb,
    dirac_integrator,
    dirac_power_series,
    dirac_sampling,
    grid,
    quadrature,
    spline,
)
from docs.spectra_tier2.diagnostics import residuals
from docs.spectra_tier2.satellites import feff_control
from scripts import cu_k_lapw
from scripts import cu_k_satellites as sat
from scripts import cu_k_solid as solid
from scripts import cu_k_validation as val

HERE = val.D / "background"
K = feff_control.K
CONTROL = sat.D / "feff_control.json"
PHASES = (sat.D / "low.json", val.D / "dispersion/ip16_32_tf.json")
FIELD_SHA = "ee812ceb2f0ad97eba5b151fbe88deb273c0760140e575a8a3136196b3b289cb"
CONTROL_SHA = "e5ed62b839120ffac99e14a3ef32aa181eb0779f3bfac6242a6fb7f043cc24e8"
TABLE_SHA = "6e611d7e8b658a84a40349e60b9917cd0449bb7d802f8da0209e4c641504e605"
AMPLITUDE = {"11", "293", "aps89_derivative", "aps92_derivative"}


def field(r, v):
    """Use the same Cu point-charge limit and interstitial as solid.phases."""
    if r[0] <= 0 or abs(r[-1] - solid.RMT) > 1e-10:
        raise ValueError("wrong field radius")
    rv = CubicSpline(np.r_[0, r], np.r_[-29.0, r * v])

    def potential(x):
        return np.where(x < solid.RMT, rv(np.minimum(x, solid.RMT)) / x, 0.0)

    return potential


def initial(potential, n):
    """Neutral Dirac 1s and integration weights on a common observable mesh."""
    r, dr, size = grid.sgrid(4 * solid.RMT, 1e-7, 0.5, n)
    x = np.where(r > 0, r, 1e-30)
    rv = x * potential(x)
    coefs = spline.splin0(r, rv, size, 0.0, 0.0)
    energy, error, p, q, _ = dirac_bound.dbound(
        -0.5 * rv[0] ** 2, 1e-11, 1, -1, r, rv, *coefs, size, r, size
    )
    if error:
        raise ArithmeticError(f"Dirac 1s failed ({error})")
    weights = quadrature.slag6_weights(size) * dr
    norm = weights @ (p * p + q * q)
    if not abs(norm - 1) < 1e-6:
        raise ArithmeticError(f"incorrect 1s norm {norm}")
    return energy, norm, (r, weights, p, q)


def dipoles(bound, potential, momenta, n):
    """Signed E1 radial integrals for energy-normalized κ=-2,+1 p waves."""
    r, weights, large, small = bound
    amplitudes = np.empty((len(momenta), 2))
    phases = np.empty_like(amplitudes)
    wr = r * weights
    for i, k in enumerate(momenta):
        energy = k**2 / (1 + np.sqrt(1 + k**2 / constants.C_SQ))
        for col, kappa in enumerate((-2, 1)):
            _, p, q, phases[i, col] = dirac_continuum.solve_dirac_continuum_shooting(
                energy,
                kappa,
                potential,
                r_max=4 * solid.RMT,
                n_grid=n,
                Z_residual=0.0,
                interp_grid=r,
            )
            amplitudes[i, col] = wr @ (large * p + small * q)
    return amplitudes, phases


def background(photon, amplitudes):
    """Length gauge unpolarized 1s E1, dropping energy-independent factors."""
    weights = np.array([coefficients.reduced_cl_j2(j, 2, 1) ** 2 for j in (3, 1)])
    return photon * ((amplitudes**2) @ weights)


def weighted(chi, mu, matrix):
    """Convolve μ₀χ and μ₀ on the same mesh, retaining the sign of χ."""
    if (
        mu.ndim != 1
        or chi.shape[-1:] != mu.shape
        or not np.isfinite(mu).all()
        or np.any(mu <= 0)
        or not np.isfinite(chi).all()
    ):
        raise ValueError("expected positive background and finite matched spectra")
    denominator = matrix @ mu
    if not np.all(np.isfinite(denominator) & (denominator > 0)):
        raise ArithmeticError("nonpositive convolved background")
    return (chi * mu) @ matrix.T / denominator


def radial(fields):
    expected = json.loads((sat.D / "threshold.json").read_text())["sources"][
        "current.npz"
    ]
    if sat.sha(fields) != FIELD_SHA or expected != FIELD_SHA:
        raise ValueError("unexpected Cu fields")
    with np.load(fields) as f:
        info = json.loads(f["metadata"].item())["1"]
        initial_field = field(f["r"], f["v1_0"])
        final_field = field(f["r"], f["v16_0"])
    inner = info["inner_eV"] / solid.HARTREE_EV
    kf, w, g = sat.loss.poles(32)
    propagation = solid.propagation(
        K,
        inner,
        poles=(w, g),
        interstitial_electrons=info["interstitial_electrons"],
        dispersion="thomas_fermi",
    )
    if propagation["kf"] != kf or not np.isclose(
        inner, info["ef_Ha"] - info["zero_Ha"], atol=1e-12, rtol=0
    ):
        raise ValueError("wrong density or energy zero")
    p = propagation["p"]
    diagnostics = dict(fields_sha256=FIELD_SHA, inner_Ha=inner, zero_Ha=info["zero_Ha"])
    results = []
    for n in (2000, 4000):
        energy, norm, bound = initial(initial_field, n)
        amp, phase = dipoles(bound, final_field, p * solid.BOHR, n)
        photon = inner - energy + 0.5 * (K * solid.BOHR) ** 2
        mu = background(photon, amp)
        diagnostics[str(n)] = dict(initial_Ha=energy, norm=norm)
        results.append(mu)
        if n == 2000:
            split = np.angle(np.exp(2j * (phase[:, 1] - phase[:, 0]))) / 2
            if abs(split).max() >= np.pi / 4:
                raise ArithmeticError("invalid scalar phase average")
            scalar = phase[:, 0] + split / 3
            table = np.column_stack([K, p, photon, amp, mu])
            for path, sl in zip(
                PHASES, (slice(0, 61, 2), slice(60, None, 2)), strict=True
            ):
                frozen = json.loads(path.read_text())
                np.testing.assert_allclose(K[sl], frozen["k"], atol=1e-12, rtol=0)
                diagnostics[path.name] = dict(
                    momentum=float(abs(p[sl] - frozen["p"]).max()),
                    phase=float(
                        abs(np.sin(scalar[sl] - np.array(frozen["p_16_0"])[:, 1])).max()
                    ),
                )
                if max(diagnostics[path.name].values()) >= 1e-9:
                    raise ArithmeticError("unmatched archived p waves")
    rel = abs(results[1] / results[0] - 1).max()
    if not rel < 0.005:
        raise ArithmeticError(f"unconverged radial mesh {rel}")
    diagnostics["max_relative_change"] = float(rel)
    return np.column_stack([table, results[1]]), diagnostics


def archive(fields, out):
    """Generate from the all-electron input or check and replay the saved table."""
    folder = HERE if fields is None else out
    csv, meta = folder / "dipoles.csv", folder / "radial.json"
    if fields is not None:
        files = [
            *PHASES,
            sat.loss.POLES,
            *(
                Path(m.__file__)
                for m in (
                    constants,
                    coefficients,
                    dirac_bound,
                    dirac_continuum,
                    dirac_coulomb,
                    dirac_integrator,
                    dirac_power_series,
                    dirac_sampling,
                    grid,
                    quadrature,
                    spline,
                    cu_k_lapw,
                    solid,
                    sat.loss,
                    sat.loss.many_pole,
                    sat.loss.electron_gas,
                )
            ),
            Path(__file__),
        ]
        hashes = {p.name: sat.sha(p) for p in files}
        table, diagnostics = radial(fields)
        if (
            hashes != {p.name: sat.sha(p) for p in files}
            or sat.sha(fields) != FIELD_SHA
        ):
            raise ValueError("changed source during dipole calculation")
        np.savetxt(
            csv,
            table,
            delimiter=",",
            comments="",
            header="k_Ainv,p_Ainv,photon_Ha,D_p32,D_p12,mu0,mu0_4000",
        )
        diagnostics.update(csv=sat.sha(csv), sources=hashes)
        meta.write_text(json.dumps(diagnostics, allow_nan=False, indent=2) + "\n")
    record = json.loads(meta.read_text())
    if record["fields_sha256"] != FIELD_SHA or record["csv"] != sat.sha(csv):
        raise ValueError("background archive changed")
    if fields is None and record["csv"] != TABLE_SHA:
        raise ValueError("unexpected archived dipoles")
    data = np.loadtxt(csv, delimiter=",", skiprows=1)
    np.testing.assert_array_equal(data[:, 0], K)
    np.testing.assert_allclose(
        background(data[:, 2], data[:, 3:5]), data[:, 5], atol=0, rtol=1e-12
    )
    if not abs(data[:, 6] / data[:, 5] - 1).max() < 0.005:
        raise ArithmeticError("unconverged archived dipoles")
    return data[:, 5:], {p.name: sat.sha(p) for p in (csv, meta)}


def curves(mu, control):
    """Share one loss map across the two methods and all temperatures."""
    atom, fine_atom = sat.spectra()
    feff, fine_feff = feff_control.spectra(control["feff_input"])
    count = len(val.series.T)
    endpoints = [0, count - 1, count, 2 * count - 1]
    full = np.concatenate([atom, feff])
    fine = np.concatenate([fine_atom, fine_feff[[0, -1]]])

    def operator(k, kernel):
        return sat.sat.conditional_map(
            k, sat.K, kernel.probability, step_eV=kernel.step_eV
        )[0]

    kernel = sat.kernel()
    m = operator(K[::2], kernel)
    flat = full @ m.T
    coarse = mu[::2, 0]
    result = weighted(full, coarse, m)
    models = dict(
        candidate=result[:count],
        feff_dipole=result[count:],
        atomx_flat=flat[:count],
        feff_flat=flat[count:],
    )
    changes = dict(
        refined=weighted(fine, mu[:, 0], operator(K, kernel)),
        radial=weighted(full[endpoints], mu[::2, 1], m),
        poles64=weighted(
            full[endpoints], coarse, operator(K[::2], sat.kernel(bins=64))
        ),
        step002=weighted(
            full[endpoints], coarse, operator(K[::2], sat.kernel(step=0.02))
        ),
    )
    errors = {
        key: dict(
            atomx=float(abs(z[:2] - result[endpoints[:2]]).max()),
            feff=float(abs(z[2:] - result[endpoints[2:]]).max()),
        )
        for key, z in changes.items()
    }
    return models, errors


def assess(models, control):
    report = val.evaluate(models, amplitude_cases=set())
    rows = report["scores"]
    if len(rows) != 15 or rows.keys() != control["scores"].keys():
        raise ValueError("missing experimental case")
    checks = {}
    for case, v in rows.items():
        # First require reproduction of both published flat-background controls.
        for model, old in (("atomx_flat", "atomx"), ("feff_flat", "candidate")):
            for key, x in v[model].items():
                np.testing.assert_allclose(
                    x, control["scores"][case][old][key], atol=1e-10, rtol=0
                )
        a, b = v["candidate"], v["atomx_flat"]
        checks[case] = {metric: a[metric] <= b[metric] for metric in ("R", "high_R")}
        if case in AMPLITUDE:
            checks[case]["high_amplitude"] = abs(a["high_amplitude"] - 1) < abs(
                b["high_amplitude"] - 1
            )
    report.update(
        checks=checks,
        passed=all(all(row.values()) for row in checks.values()),
        room_temperature_delta_R={
            name: {
                window: residuals.decompose(
                    np.array(
                        [
                            rows["293"][m][prefix + "amplitude"]
                            for m in ("candidate", name)
                        ]
                    ),
                    np.array(
                        [rows["293"][m][prefix + "R"] for m in ("candidate", name)]
                    ),
                )
                for window, prefix in (("full", ""), ("high", "high_"))
            }
            for name in ("atomx_flat", "feff_dipole")
        },
        strict_lower={
            name: {
                metric: sum(
                    v["candidate"][metric] < v[name][metric] for v in rows.values()
                )
                for metric in ("R", "high_R")
            }
            for name in ("atomx_flat", "feff", "feff_dipole")
        },
    )
    return report


def run(out, fields=None):
    out.mkdir(parents=True, exist_ok=True)
    files = [
        CONTROL,
        HERE / "protocol.md",
        sat.loss.POLES,
        feff_control.ARCHIVE,
        *(
            sat.D / f"{stem}.{ext}"
            for stem in ("threshold", "midpoints")
            for ext in ("json", "csv")
        ),
        Path(__file__),
        *(
            Path(m.__file__)
            for m in (
                feff_control,
                residuals,
                sat,
                sat.sat,
                sat.loss,
                val,
                coefficients,
                constants,
                val.series,
                val.report,
                val.aps,
                val.transfer,
                val.foil,
            )
        ),
    ]
    hashes = {p.name: sat.sha(p) for p in files}
    if hashes[CONTROL.name] != CONTROL_SHA:
        raise ValueError("changed FEFF control")
    control = json.loads(CONTROL.read_text())
    mu, archive_hashes = archive(fields, out)
    models, errors = curves(mu, control)
    report = assess(models, control)
    limits = dict(refined=0.005, poles64=0.005, step002=1e-4)
    report["sources"].update(hashes, **archive_hashes)
    report.update(
        numerical_errors=errors,
        numerical_pass=all(max(errors[k].values()) < tol for k, tol in limits.items()),
        labels=dict(
            candidate="atomx + satellites + dipole",
            feff_dipole="FEFF10 + atomx satellites + atomx dipole",
            atomx_flat="atomx + satellites",
            feff_flat="FEFF10 + atomx satellites",
            baseline="bare atomx TF32",
            feff="bare FEFF10",
        ),
        predictions_f64le_sha256={
            name: feff_control.digest(a) for name, a in models.items()
        },
    )
    if hashes != {p.name: sat.sha(p) for p in files}:
        raise ValueError("source changed during scoring")
    (out / "report.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )
    print(report["strict_lower"], errors, report["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--fields", type=Path, help="regenerate dipoles from the frozen current.npz"
    )
    args = parser.parse_args()
    run(args.out, args.fields)
