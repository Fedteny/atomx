"""Cu foil finite Dirac 1s source test with a common conditional loss kernel."""

import argparse
import hashlib
import json
from math import factorial
from pathlib import Path

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import roots_legendre, spherical_jn

from docs.p0_next import foil
from scripts import cu_k_background as bg
from scripts import cu_k_satellites as model

sat = model.sat
HERE = Path(__file__).resolve().parent
COLUMNS = "4e09c1bd508e22b4a5b052d44868192e830c29274be8d0e4f0720e2fcf7ba8ef"
FOIL_SHA = "c9939a70d1e42f0fb55ff8d16616e1a82f1f930f77e63488a7d051d23c814ab9"
STOP = sat.EV_A2 * 81
K = foil.K
KF, W, G = model.loss.poles(32)
ALPHA = KF**2 / 3
CHECK = 1e-10


def field(path):
    """Store only the neutral potential columns required to replay the 1s solve."""
    if path is None:
        stored = json.loads((HERE / "hole.json").read_text())["field"]
        r, v = stored["r_bohr"], stored["v1_0_Ha"]
    else:
        if model.sha(path) != bg.FIELD_SHA:
            raise ValueError("wrong crystal fields")
        with np.load(path, allow_pickle=False) as f:
            r, v = f["r"], f["v1_0"]
    columns = np.array([r, v], dtype="<f8")
    if (
        columns.shape != (2, 350)
        or hashlib.sha256(columns.tobytes()).hexdigest() != COLUMNS
    ):
        raise ValueError("wrong neutral field columns")
    return dict(
        source_sha256=bg.FIELD_SHA,
        columns_sha256=COLUMNS,
        r_bohr=columns[0].tolist(),
        v1_0_Ha=columns[1].tolist(),
    )


def radial(columns, n):
    potential = bg.field(np.asarray(columns["r_bohr"]), np.asarray(columns["v1_0_Ha"]))
    energy, norm, (r, weights, p, q) = bg.initial(potential, n)
    archived = json.loads((bg.HERE / "radial.json").read_text())
    if archived["fields_sha256"] != bg.FIELD_SHA:
        raise ValueError("changed radial source")
    foil.check(energy, archived[str(n)]["initial_Ha"], 1e-9)
    foil.check(norm, 1.0, CHECK)
    mass = weights * (p * p + q * q) / norm
    # j0(z)=sin(z)/z. Uniform Taylor remainder at q<=5 bohr^-1,
    # based on the next even moment of the absolute quadrature weights.
    coeffs = []
    for m in range(80):
        power = r ** (2 * m) / float(factorial(2 * m + 1))
        bound = float((abs(mass) @ power) * 5.0 ** (2 * m))
        if bound <= 1e-14:
            break
        coeffs.append((-1.0) ** m * (mass @ power))
    else:
        raise ArithmeticError("1s form factor did not converge")
    probe = np.linspace(0, 5, 129)
    direct = spherical_jn(0, np.outer(probe, r)) @ mass
    expanded = np.polynomial.polynomial.polyval(probe**2, coeffs)
    foil.check(direct[0], 1, CHECK)
    foil.check(expanded, direct, CHECK)
    return (
        r,
        mass,
        np.asarray(coeffs),
        dict(
            energy_Ha=energy,
            norm=norm,
            rms_radius_bohr=np.sqrt(mass @ (r * r)),
            F0=direct[0],
            F5=direct[-1],
            terms=len(coeffs),
            remainder_bound=bound,
            max_form_error=np.max(abs(direct - expanded)),
        ),
    )


def grid(step):
    n = int(STOP / step) + 1
    if n > sat.MAX_BINS or W.min() * sat.HARTREE_EV <= 0.5 * step:
        raise ValueError("unresolved energy bins")
    return (np.arange(n) + 0.5) * step / sat.HARTREE_EV


def inverse(energy, w):
    diff = np.maximum(energy**2 - w**2, 0.0)
    return np.sqrt(2 * diff / (np.sqrt(ALPHA**2 + diff) + ALPHA))


def integrate(r, mass, step):
    """Independent direct sinc integral, including events at arbitrarily large q."""
    edge = grid(step)[-1]

    def values(q):
        omega = np.sqrt(W**2 + q * q * (ALPHA + 0.25 * q * q))
        point = G * W**2 / (np.pi * omega**3)
        f2 = (np.sinc(q * r / np.pi) @ mass) ** 2
        window = omega <= edge
        return np.array(
            [
                point.sum(),
                point @ omega,
                point[window].sum(),
                f2 * point.sum(),
                f2 * (point @ omega),
                f2 * point[window].sum(),
            ]
        )

    result, error, status = quad_vec(
        values,
        0,
        np.inf,
        epsabs=1e-12,
        epsrel=1e-12,
        points=np.unique(inverse(edge, W)),
        full_output=True,
    )
    if not status.success or not error < CHECK:
        raise ArithmeticError("q integral did not converge")
    foil.check(result[1], (G * W / (2 * np.sqrt(W + ALPHA))).sum(), CHECK)
    return result[:3], result[3:], error


def kernel(coeffs, moments, step, order):
    """Integrate each loss bin over q, never interpolating a convolved curve."""
    mean, moment, inside = moments
    edges = grid(step)
    nodes, weights = roots_legendre(order)
    rate = np.zeros(len(edges))
    for w, g in zip(W, G, strict=True):
        start = edges.searchsorted(w, side="right")
        if start == len(edges):
            continue
        q = inverse(edges[start - 1 :], w)
        if q[-1] > 5:
            raise ValueError("form factor domain exceeded")
        h = np.diff(q) / 2
        for node, weight in zip(nodes, weights, strict=True):
            q2 = (q[:-1] + (1 + node) * h) ** 2
            f = np.polynomial.polynomial.polyval(q2, coeffs)
            omega2 = w * w + q2 * (ALPHA + q2 / 4)
            rate[start:] += (weight * g * w * w / np.pi) * h * f**2 / omega2**1.5
    foil.check(rate.sum(), inside, CHECK)
    pmf, orders, tail = sat.compound_prefix(rate, mean)
    overflow = max(0.0, 1 - pmf.sum())
    foil.check(pmf[0], np.exp(-mean), CHECK)
    foil.check(pmf.sum() + overflow, 1, CHECK)
    # Panjer's recursion on a fixed set of bins independently checks
    # the Fourier convolution. No out-of-window event can return.
    j = np.arange(len(rate)) * rate
    sample = np.unique(np.linspace(1, len(j) - 1, 129, dtype=int))
    check = np.array([(j[1 : i + 1] @ pmf[i - 1 :: -1]) / i for i in sample])
    foil.check(pmf[sample], check, CHECK)
    if pmf.sum() > np.exp(inside - mean) + CHECK or pmf.min() < 0 or tail > 1e-14:
        raise ArithmeticError("invalid probability prefix")
    return sat.HoleLoss(
        step, rate, pmf, mean, moment * sat.HARTREE_EV, overflow, orders, tail
    ), abs(rate.sum() - inside)


def bare_curves():
    data = json.loads(foil.val.transfer.checked(bg.CONTROL, bg.CONTROL_SHA))
    feff, _ = foil.control.spectra(data["feff_input"])
    atomx, _ = model.spectra()
    frozen = json.loads(
        foil.val.transfer.checked(foil.held.HERE / "frozen.json", foil.held.FROZEN_SHA)
    )
    cold = [frozen["chi_10K"][m] for m in ("atomx", "feff")]
    return np.concatenate(
        [np.stack([atomx, feff], axis=1), np.asarray(cold)[None, :, :]]
    )


def stats(loss):
    return dict(
        mean_count=loss.mean_count,
        first_eV=loss.mean_eV,
        P_zero=loss.probability[0],
        P_overflow=loss.overflow,
        orders=loss.orders,
        order_tail=loss.order_tail,
    )


def compute(columns):
    bare = bare_curves().reshape(-1, 91)
    radial_data = {n: radial(columns, n) for n in (2000, 4000)}
    result = dict(radial={str(n): values[-1] for n, values in radial_data.items()})
    checks, integrated, references = {}, {}, {}
    for name, n, step, order, tolerance in (
        ("main", 4000, 0.01, 10, 0),
        ("radial_2000", 2000, 0.01, 10, 1e-8),
        ("gauss_16", 4000, 0.01, 16, 1e-8),
        ("energy_005", 4000, 0.005, 10, 1e-4),
    ):
        r, mass, coeffs, _ = radial_data[n]
        if (n, step) not in integrated:
            integrated[n, step] = integrate(r, mass, step)
        point, finite, error = integrated[n, step]
        source, rate_err = kernel(coeffs, finite, step, order)
        test, point_err = kernel([1.0], point, step, order)
        if step not in references:
            references[step] = model.kernel(step=step)
        reference = references[step]
        foil.check(test.probability, reference.probability, CHECK)
        foil.check(test.intensity, reference.intensity, CHECK)
        foil.check(test.mean_eV, reference.mean_eV, CHECK)
        foil.check(test.mean_count, reference.mean_count, CHECK)
        base = model.apply(bare, reference)[0]
        foil.check(model.apply(bare, test)[0], base, CHECK)
        candidate = model.apply(bare, source)[0]
        if name == "main":
            primary = candidate
            original = base
            result.update(point=stats(reference), finite=stats(source))
        foil.check(candidate, primary, tolerance)
        checks[name] = dict(
            q_error=error,
            rate_error=rate_err,
            point_rate_error=point_err,
            max_pmf_point_error=np.max(abs(test.probability - reference.probability)),
            max_chi_change=np.max(abs(candidate - primary)),
            max_effect_change=np.max(abs((candidate - base) - (primary - original))),
        )
    return (
        original.reshape(-1, 2, len(K)),
        primary.reshape(-1, 2, len(K)),
        dict(**result, checks=checks),
    )


def select(curves, key):
    if key == "cooling":
        return curves[0] - curves[-2]
    if key.startswith("nsls91_"):
        return curves[-1]
    if key.startswith("aps"):
        return curves[-2]
    return curves[foil.TEMPS.index(key)]


def archived_bound(original, candidate):
    """Reproduce the 293 K middle-band bound even without the experimental ZIP."""
    report = json.loads(foil.val.transfer.checked(HERE / "foil.json", FOIL_SHA))
    archive = report["cases"]["293"]["middle"]
    r = np.asarray(archive["R"])
    projection = np.asarray(archive["signed_projection"])
    # ||z||² / ||y||² = 1 + 2 <z-y,y>/||y||² + R. Recover the norm twice.
    mask = foil.WINDOWS["middle"]
    old = (select(original, "293") * K**2)[:, mask]
    new = (select(candidate, "293") * K**2)[:, mask]
    norms = np.linalg.norm(old, axis=1) / np.sqrt(1 + 2 * projection + r)
    foil.check(norms[0], norms[1], CHECK)
    shift = np.linalg.norm(new - old, axis=1) / norms[0]
    a, f = np.sqrt(r)
    lower_gap = max(0.0, a - shift[0]) ** 2 - (f + shift[1]) ** 2
    return dict(
        target_norm=norms[0],
        minimum_shift=a - f,
        joint_shift=shift.sum(),
        minimum_remaining_gap=lower_gap,
        maximum_gap_reduction=r[0] - r[1] - lower_gap,
    )


def scores(original, candidate, bound):
    targets, reference, audit = foil.spectra()
    cases = {}
    for name, y in targets.items():
        before = select(original, name)
        after = select(candidate, name)
        foil.check(before, reference[name], CHECK)
        rows = {}
        for window, mask in foil.WINDOWS.items():
            norm = np.linalg.norm(y[mask])
            old = np.linalg.norm((before * K**2 - y)[:, mask], axis=1) / norm
            new = np.linalg.norm((after * K**2 - y)[:, mask], axis=1) / norm
            effect = np.linalg.norm(((after - before) * K**2)[:, mask], axis=1) / norm
            required = max(0.0, old[0] - old[1])
            if (abs(new - old) > effect + 1e-12).any():
                raise ArithmeticError("violated reverse triangle inequality")
            rows[window] = dict(
                point_R=(old**2).tolist(),
                finite_R=(new**2).tolist(),
                shift_norms=effect.tolist(),
                joint_shift=effect.sum(),
                minimum=required,
                finite_gap=new[0] ** 2 - new[1] ** 2,
            )
        cases[name] = rows
    warm = [key for key in foil.TEMPS if int(key) >= 100]
    external = [key for key in cases if key not in foil.TEMPS]
    room = cases["293"]["middle"]
    foil.check(room["joint_shift"], bound["joint_shift"], CHECK)
    foil.check(room["minimum"], bound["minimum_shift"], CHECK)
    foil.check(
        np.linalg.norm(targets["293"][foil.WINDOWS["middle"]]),
        bound["target_norm"],
        CHECK,
    )
    if room["finite_gap"] < bound["minimum_remaining_gap"] - CHECK:
        raise ArithmeticError("gap violates the archived bound")
    failures = {
        "warm_middle": [key for key in warm if cases[key]["middle"]["finite_gap"] > 0],
        "high": [key for key, c in cases.items() if c["high"]["finite_gap"] >= 0],
        "cooling_and_external": [
            key
            for key in external
            if cases[key]["full"]["finite_R"][0] > cases[key]["full"]["point_R"][0]
        ],
    }
    return dict(
        models=["atomx", "feff"],
        point_max_score_error=audit["max_score_error"],
        fraction_of_minimum_293=room["joint_shift"] / room["minimum"],
        failures=failures,
        passed=not any(failures.values()),
        cases=cases,
    )


def run(fields=None, *, physics_only=False):
    columns = field(fields)
    original, candidate, physics = compute(columns)
    files = (
        Path(__file__),
        Path(foil.__file__),
        Path(bg.__file__),
        Path(model.__file__),
        Path(sat.__file__),
        model.loss.POLES,
        bg.HERE / "radial.json",
        bg.CONTROL,
        foil.held.HERE / "frozen.json",
        foil.SCORES,
        HERE / "foil.json",
    )
    report = dict(
        sources={p.name: model.sha(p) for p in files}, field=columns, physics=physics
    )
    report["bound_293"] = archived_bound(original, candidate)
    if not physics_only:
        report["scores"] = scores(original, candidate, report["bound_293"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fields",
        type=Path,
        help="original checked current.npz instead of the included columns",
    )
    parser.add_argument(
        "--physics-only", action="store_true", help="skip experimental reduction"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.fields, physics_only=args.physics_only), indent=2, allow_nan=False
        )
    )
