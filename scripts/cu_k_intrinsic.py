"""Conditional core-hole and interference diagnostic for Cu K single returns.

Frozen point-hole optical poles, a prescribed constant-speed round trip,
and a static subtraction. The pure projectile cumulant is an audit only.
This script does not define a production loss spectrum. See the derivation,
predeclared tests and scope in docs/spectra_tier2/loss/.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import roots_legendre, sici

from atomx import constants
from atomx.scattering import closed_paths, debye, electron_gas, many_pole, real_space
from scripts import cu_k_bending as bend
from scripts import cu_k_solid as solid
from scripts import cu_k_temperature as series
from scripts import excited_cu_score as foil
from scripts import tier2_cu_predict as predict
from scripts import tier2_cu_report as report
from scripts import tier2_cu_shells as shells

DOC = Path(__file__).resolve().parents[1] / "docs/spectra_tier2/loss"
POLES = DOC / "poles.json"
SCF = DOC.parents[1] / "cu_k_solid/metrics.json"
EXPECTED = "427fd95edfa2b27038f9907850da02aaaa548e33d47ebabba1d747027c3676a0"
K = foil.GRID
BOHR = constants.BOHR_RADIUS_M * 1e10


def export_poles(archive):
    """Extract archived 32/64 optical poles after checking the frozen source."""
    if foil.sha256(Path(archive)) != predict.IDENTITY["source_sha256"]:
        raise ValueError("unknown electronic snapshot")
    data = dict(archive_sha256=foil.sha256(Path(archive)))
    with np.load(archive, allow_pickle=False) as z:
        for bins in (32, 64):
            prefix = f"ip16_{bins}_"
            if bins == 32:
                data.update(
                    kf_bohr_inv=float(z[prefix + "kf"]),
                    optical_sha256=z[prefix + "optical_sha256"].item(),
                )
            if (
                data["kf_bohr_inv"] != z[prefix + "kf"]
                or data["optical_sha256"] != z[prefix + "optical_sha256"]
            ):
                raise ValueError("mismatched optical input")
            data[str(bins)] = {
                key: z[prefix + key].tolist() for key in ("omega_Ha", "strengths")
            }
    return (json.dumps(data, allow_nan=False, indent=2) + "\n").encode()


def poles(bins):
    if foil.sha256(POLES) != EXPECTED:
        raise ValueError("changed Cu poles")
    data = json.loads(POLES.read_text())
    if data["archive_sha256"] != predict.IDENTITY["source_sha256"]:
        raise ValueError("incompatible Cu electronic archive")
    return data["kf_bohr_inv"], *(
        np.array(data[str(bins)][key]) for key in ("omega_Ha", "strengths")
    )


def moments(kf, omega, g):
    """Integrated point-hole count and first loss moment in Ha on [0, infinity)."""
    alpha = 0.6 * kf**2

    def kernel(q):
        w = np.sqrt(omega**2 + q * q * (alpha + q * q / 4))
        return np.stack([g * omega**2 / (np.pi * w**3), g * omega**2 / (np.pi * w**2)])

    values, error, info = quad_vec(
        kernel, 0, np.inf, epsabs=1e-12, epsrel=1e-12, full_output=True
    )
    if not info.success or error > 1e-9:
        raise ArithmeticError("point-hole quadrature failed")
    exact = g * omega / (2 * np.sqrt(omega + alpha))
    diff = float(abs(exact - values[1]).sum())
    if diff > 1e-9:
        raise ArithmeticError("first moment gate failed")
    a, first = values.sum(axis=1)
    return dict(
        a=a,
        elastic=np.exp(-a),
        first_Ha=first,
        first_eV=first * constants.HARTREE_EV,
        first_abs_error_Ha=diff,
        static_sum=g.sum(),
    )


def _primitives(x):
    """Si(x), Cin(x), and (1 - cos x)/x with the analytic origin limits."""
    si, ci = sici(x)
    small = abs(x) < 1e-3
    t = np.where(small, 1.0, abs(x))
    cin = np.where(small, x * x * (0.25 - x * x / 96), np.euler_gamma + np.log(t) - ci)
    return si, cin, np.sin(x / 2) * np.sinc(x / (2 * np.pi))


def mode(a, b):
    """Point-core, cross and real pure-projectile exponents per oscillator.

    a = q R, b = Omega R/v, unit oscillator strength |V/Omega|^2.
    The pure-projectile result only checks the real-part norm decomposition.
    """
    a, b = np.broadcast_arrays(a, b)
    hole = np.expm1(-2j * b)
    sp, cp, hp = _primitives(b + a)
    sm, cm, hm = _primitives(b - a)
    ds, dc = sp - sm, cp - cm
    denominator = np.where(a == 0, 1.0, a)
    c, s = np.cos(b), np.sin(b)
    cross = 2j * b * np.exp(-1j * b) * (c * ds + s * dc) / denominator
    electron = -(b * b * (ds - (hp - hm)) + b * c * (s * ds - c * dc)) / denominator
    return (
        hole,
        np.where(a == 0, -2 * hole, cross),
        np.where(a == 0, hole.real, electron),
    )


def residual(hole, cross, *, charge=1):
    """Remove the pure-projectile factor in log space. No GW or lifetime here."""
    return charge**2 * hole + charge * cross


def quadrature(cutoff, order):
    """Low-q logarithmic panels then equal panels in recoil energy q^2/2."""
    x, w = roots_legendre(order)
    edges = np.r_[
        0, np.geomspace(2.0**-10, 2.0, 12), np.sqrt(np.arange(8, cutoff**2 + 1, 4))
    ]
    scale = np.diff(edges) / 2
    q = edges[:-1, None] + scale[:, None] * (1 + x)
    return q.ravel(), (scale[:, None] * w).ravel()


def cumulants(radii_A, p_Ainv, spectrum, *, cutoff, order):
    """Integrate real and complex exponents by shell, k and mode, in atomic units."""
    kf, omega, g = spectrum
    q, dq = quadrature(cutoff, order)
    w = np.sqrt(omega[:, None] ** 2 + q**2 * (0.6 * kf**2 + q**2 / 4))
    weight = (dq * (g * omega**2)[:, None] / (np.pi * w**3)).ravel()
    x = np.broadcast_to(q, w.shape).ravel()
    w = w.ravel()
    radii = np.asarray(radii_A) / BOHR
    velocity = np.asarray(p_Ainv) * BOHR
    values = np.empty((3, len(radii), len(velocity)), complex)
    for j, r in enumerate(radii):
        for k, v in enumerate(velocity):
            for i, component in enumerate(mode(x * r, w * r / v)):
                values[i, j, k] = component @ weight
    if (
        not np.isfinite(values).all()
        or max(np.max(values[2].real), np.max(values.sum(0).real)) > 1e-9
    ):
        raise ArithmeticError("invalid vacuum return")
    return values


def single_returns(electronic, temperatures):
    """One complex p-trace per complete shell, retaining attenuation once."""
    xyz, p, delta, decay = electronic
    shell = np.rint(np.sum((xyz / 1.8075) ** 2, axis=1)).astype(int)
    ids, reps, mult = np.unique(shell[1:], return_index=True, return_counts=True)
    if len(ids) != 9 or mult.sum() != 176:
        raise ArithmeticError("incomplete single scattering")
    radius = 1.8075 * np.sqrt(ids)
    axes = np.outer(radius, [0, 0, 1])
    waves = np.empty((len(radius), len(p)), complex)
    ell = np.repeat(np.arange(13), 2 * np.arange(13) + 1)
    for i, u in enumerate(
        real_space._translation_blocks(np.vstack((axes, -axes)), p, 12)
    ):
        outgoing, back = np.split(u, 2)
        t = np.expm1(2j * delta[i, reps + 1][:, ell]) / 2
        trace = np.einsum(
            "cij,cji->c", back[:, 1:4], t[:, :, None] * outgoing[:, :, 1:4]
        )
        waves[:, i] = (
            mult * np.exp(2j * delta[i, 0, 1] - 2 * decay[i] * radius) * trace / 3
        )
    pairs = np.array(
        [debye.correlated_debye_msrd(radius, temperature_K=t) for t in temperatures]
    )
    paths = waves[None] * np.exp(-2 * p**2 * pairs[:, :, None])
    ref = closed_paths.closed_paths_temperatures(
        *electronic, temperatures_K=temperatures, half_length_A=8, max_legs=2
    )
    err = np.max(abs(paths.real.sum(axis=1) - np.stack([r["exact"][0] for r in ref])))
    if err > 1e-9:
        raise ArithmeticError("single returns disagree with full path enumeration")
    return radius, paths, err


def audit_host(spectrum):
    kf, omega, g = spectrum
    scf = json.loads(SCF.read_text())["scf"]["1"]
    host = solid.propagation(
        K,
        scf["inner_eV"] / constants.HARTREE_EV,
        poles=(omega, g),
        interstitial_electrons=scf["interstitial_electrons"],
    )
    data = predict._compact_tables(predict.COMPACT)
    error = {
        k: np.max(abs(host[k] - data["ip16_32_" + k]))
        for k in ("p", "electronic", "core")
    }
    error["kf"] = abs(host["kf"] - kf)
    if max(error.values()) > 1e-10:
        raise ArithmeticError("host dispersion and loss gate failed")
    return host, error


def diagnostics():
    spectrum = poles(32)
    host, err = audit_host(spectrum)
    electronic, _ = predict.inputs(predict.COMPACT)
    radii, returns, single_err = single_returns(electronic, series.T)
    p = host["p"]
    coarse = cumulants(radii, p, spectrum, cutoff=16, order=20)
    exact = cumulants(radii, p, spectrum, cutoff=32, order=24)
    more = cumulants(radii, p[::30], poles(64), cutoff=32, order=24)
    quad_err = np.max(abs(exact - coarse), axis=(1, 2))
    pole_err = np.max(abs(exact[:, :, ::30] - more), axis=(1, 2))
    if np.any(quad_err[:2] >= 2e-4):
        raise ArithmeticError("momentum quadrature failed")
    h, x, e = exact
    correction = residual(h, x)
    gw = -2 * radii[:, None] * host["electronic"]
    combined = np.exp(gw + correction.real)
    if foil.sha256(bend.BASE) != bend.EXPECTED[bend.BASE.name]:
        raise ValueError("changed Cu temperature baseline")
    base = bend.baseline()[0]
    # Keep every other scattering event and the original propagation untouched.
    curves = {"baseline": base}
    for name, exponent in (("hole", h), ("pair", correction)):
        curves[name] = base + (returns * np.expm1(exponent)).real.sum(axis=1)
        if not np.isfinite(curves[name]).all() or curves[name].min() < -1 - 1e-9:
            raise ArithmeticError("invalid total absorption")
    checks = dict(
        host_max_abs=err,
        single_max_abs=float(single_err),
        quadrature_max_abs=quad_err.tolist(),
        poles_max_abs=pole_err.tolist(),
        poles_passed=bool(np.all(pole_err[:2] < 0.01)),
        largest_mixed_modulus=combined.max(),
        gain_free=bool(combined.max() <= 1 + 1e-9),
        largest_trajectory_log_discrepancy=np.max(abs(gw - e.real)),
        first_shell_electron_gw=gw[0, ::30].tolist(),
        first_shell_electron_trajectory=e[0, ::30].real.tolist(),
        first_shell_increment_modulus=np.exp(correction[0, ::30].real).tolist(),
        first_shell_increment_phase=correction[0, ::30].imag.tolist(),
        max_normalized_hole_modulus=np.max(np.exp(h.real)),
        max_normalized_pair_modulus=np.max(np.exp((h + x + e).real)),
    )
    table = np.column_stack(
        [
            np.repeat(radii, len(K)),
            np.tile(K, len(radii)),
            *(z.ravel() for z in (h.real, h.imag, x.real, x.imag, e.real, gw)),
        ]
    )
    return checks, table, curves


def scores(curve, y):
    data = report.scores(curve, y)
    high = K >= 7
    data["high_r"] = float(np.corrcoef(y[high], (curve * K**2)[high])[0, 1])
    return data


def score_series(curves):
    y = series.targets(foil.ARCHIVE)
    rows = {}
    for i, t in enumerate(series.T):
        rows[str(t)] = {
            name: scores(values[i], y[i]) for name, values in curves.items()
        }
    rows["cooling"] = {
        name: scores(values[0] - values[-1], y[0] - y[-1])
        for name, values in curves.items()
    }
    metadata = {}
    for key, (target, details) in bend.aps_targets().items():
        rows[key] = {
            name: scores(values[-1], target) for name, values in curves.items()
        }
        metadata[key] = details
    gates = {}
    for key in ("11", "293", "aps_derivative"):
        base, new = rows[key]["baseline"], rows[key]["pair"]
        gates[key] = dict(
            high_amplitude=bool(
                abs(new["high_amplitude"] - 1) < abs(base["high_amplitude"] - 1)
            ),
            high_R=bool(new["high_R"] < base["high_R"]),
            R=bool(new["R"] <= base["R"]),
        )
    gates["cooling"] = {
        "R": bool(rows["cooling"]["pair"]["R"] <= rows["cooling"]["baseline"]["R"])
    }
    return dict(
        scores=rows,
        criteria=gates,
        score_passed=all(all(z.values()) for z in gates.values()),
        foil_sha256=dict(zip(series.MEMBERS, series.DIGESTS, strict=True)),
        aps_inputs=metadata,
        aps_sha256={
            name: bend.aps.SHA256[name] for name in [bend.aps.XDI, bend.aps.REDUCER]
        },
    )


def run(out, *, theory_only=False):
    out.mkdir(parents=True, exist_ok=True)
    checks, table, curves = diagnostics()
    files = [
        Path(__file__),
        DOC / "protocol.md",
        SCF,
        POLES,
        bend.BASE,
        predict.COMPACT,
        *(
            Path(m.__file__)
            for m in (
                constants,
                closed_paths,
                debye,
                real_space,
                electron_gas,
                many_pole,
                solid,
                bend,
                series,
                foil,
                predict,
                report,
                shells,
                bend.aps,
            )
        ),
    ]
    report_data = dict(
        source_sha256={f.name: foil.sha256(f) for f in files},
        model="prescribed round-trip point charges on the nine single-scattering shells only",
        moments={str(n): moments(*poles(n)) for n in (32, 64)},
        checks=checks,
        experiment_evaluated=not theory_only,
    )
    np.savetxt(
        out / "exponents.csv",
        table,
        delimiter=",",
        comments="",
        header="R_A,k_Ainv,hole_real,hole_imag,cross_real,cross_imag,electron_real,gw_real",
    )
    np.savetxt(
        out / "predictions.csv",
        np.column_stack(
            [
                np.repeat(series.T, len(K)),
                np.tile(K, len(series.T)),
                *(v.ravel() for v in curves.values()),
            ]
        ),
        delimiter=",",
        comments="",
        header="T_K,k_Ainv,baseline,hole,pair",
    )
    if not theory_only:
        report_data.update(score_series(curves))
        report_data["passed"] = (
            report_data["score_passed"]
            and checks["poles_passed"]
            and checks["gain_free"]
        )
    (out / "metrics.json").write_text(
        json.dumps(report_data, indent=2, allow_nan=False) + "\n"
    )
    return report_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--theory-only",
        action="store_true",
        help="skip the Cu foil and APS comparisons",
    )
    result = run(**vars(parser.parse_args()))
    print(json.dumps(result["checks"], indent=2, allow_nan=False))
    if result.get("passed") is False:
        raise SystemExit("Prespecified loss gate failed. Metrics and spectra retained.")
