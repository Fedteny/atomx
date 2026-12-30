"""Frozen Cu K ablations with all-electron fields, bulk GW and lattice disorder."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from atomx.constants import BOHR_RADIUS_M, HARTREE_EV
from atomx.scattering import real_space
from atomx.scattering.debye import correlated_debye_msrd
from atomx.scattering.electron_gas import on_shell_self_energy
from atomx.scattering.many_pole import loss_poles, many_pole_self_energy
from scripts.cu_k_fields import digest
from scripts.cu_k_lapw import RMT, A
from scripts.excited_cu_score import GRID

BOHR = BOHR_RADIUS_M * 1e10
WIDTH_EV = 1.729


def propagation(
    k_Ainv,
    inner_Ha,
    *,
    poles=None,
    interstitial_electrons=None,
    dispersion="high_frequency",
):
    """First-order dispersion relative to the Fermi surface, no fitted edge shift."""
    if poles is None and dispersion != "high_frequency":
        raise ValueError("Thomas-Fermi dispersion requires optical poles")
    k = k_Ainv * BOHR
    density = 4 / A**3
    if interstitial_electrons is not None:
        if poles is None or not 0 < interstitial_electrons < 29:
            raise ValueError("expected interstitial charge and optical poles")
        density = interstitial_electrons / (A**3 / 4 - 4 * np.pi * RMT**3 / 3)
    kf = (3 * np.pi**2 * density) ** (1 / 3)
    # Gas excitation and bulk kinetic energy share the excess above EF,
    # not the bottom of the gas and crystal potentials.
    momenta = np.r_[kf, np.hypot(k, kf)]
    values = (
        on_shell_self_energy(momenta, kf)
        if poles is None
        else many_pole_self_energy(momenta, kf, *poles, dispersion=dispersion)
    )
    sigma = values[1:] - values[0]
    p0 = np.sqrt(k * k + 2 * inner_Ha)
    p = np.sqrt(p0**2 - 2 * sigma.real)
    if not np.all(p > 0) or np.any(sigma.imag > 0):
        raise ArithmeticError("nonpropagating or active optical field")
    return dict(
        k=k_Ainv,
        p0=p0 / BOHR,
        p=p / BOHR,
        kf=kf,
        sigma_Ha=sigma,
        electronic=-sigma.imag / (p * BOHR),
        core=WIDTH_EV / (2 * HARTREE_EV * p * BOHR),
    )


def phases(r, field, p, *, n_grid=2000):
    """Interpolate rV, extending to r=0 by the Cu point-charge limit."""
    if r[0] <= 0 or not np.isclose(r[-1], RMT, atol=1e-10, rtol=0):
        raise ValueError("wrong field radius")
    spline = CubicSpline(np.r_[0, r], np.r_[-29.0, r * field])

    def potential(x):
        return spline(np.minimum(x, RMT)) / x

    return real_space.spherical_phases(
        p * BOHR, potential, RMT, 14, n_grid=n_grid, interstitial_Ha=0.0
    )


def prepare(
    fields,
    output,
    *,
    optical=None,
    bins=32,
    interstitial=False,
    dispersion="high_frequency",
):
    with np.load(fields) as f:
        info = json.loads(f["metadata"].item())
        poles = None
        if optical is not None:
            with np.load(optical) as data:
                meta = json.loads(data["metadata"].item())
                if abs(meta["inverse_sum"] - 1) >= 0.03:
                    raise ArithmeticError("optical static screening failed")
                poles = loss_poles(data["energy"], data["elf"], bins=bins)
        a = propagation(
            GRID,
            info["1"]["inner_eV"] / HARTREE_EV,
            poles=poles,
            dispersion=dispersion,
            interstitial_electrons=info["1"]["interstitial_electrons"]
            if interstitial
            else None,
        )
        if dispersion != "high_frequency":
            a["dispersion"] = dispersion
        if poles is not None:
            a.update(
                omega_Ha=poles[0],
                strengths=poles[1],
                bins=bins,
                optical_sha256=digest(optical),
            )
        a["fields_sha256"] = digest(fields)
        probe = np.array([0, 30, 60])
        groups = [
            ("k", ["1_0"]),
            ("p0", ["1_0", "16_0", "16_2"]),
            ("p", ["1_0", "16_0", "16_2", "8_0", "8_2"]),
        ]
        if poles is not None:
            groups = [("p", ["1_0", "16_0", "16_2"])]
        for group, sites in groups:
            for site in sites:
                label = group + "_" + site
                scalar, spin = phases(f["r"], f["v" + site], a[group])
                _, fine = phases(f["r"], f["v" + site], a[group][probe], n_grid=4000)
                err = np.max(abs(np.sin(fine - spin[probe])))
                print(label, "radial", err, flush=True)
                if not err < 0.001:
                    raise ArithmeticError("radial phase refinement failed")
                a[label] = scalar
                a["spin_" + label] = spin
                a["fine_" + label] = fine
    np.savez_compressed(output, **a)


def lattice(shell):
    """Centered fcc shells through 6 Å. Site order shared with first-shell control."""
    if shell not in (2, 4, 6, 8, 10):
        raise ValueError("unsupported Cu cluster")
    points = [
        p
        for p in product(range(-3, 4), repeat=3)
        if sum(p) % 2 == 0 and sum(x * x for x in p) <= shell
    ]
    indices = np.array(sorted(points, key=lambda p: sum(x * x for x in p)))
    return indices * 1.8075, (indices**2).sum(1)


def site_data(a, shell, group="p", center=16, neighbor=16, lmax=12):
    xyz, s = lattice(shell)
    d = np.stack(
        [
            a[group + "_" + key][:, : lmax + 1]
            for key in ("1_0", f"{center}_0", f"{neighbor}_{2 if neighbor != 1 else 0}")
        ],
        axis=1,
    )
    return xyz, d[:, (s == 0).astype(int) + 2 * (s == 2)]


def model(
    a,
    shell,
    *,
    group="p",
    center=16,
    neighbor=16,
    loss=True,
    core=True,
    temperature=293.0,
    lmax=12,
):
    xyz, d = site_data(a, shell, group, center, neighbor, lmax)
    if group != "p" and (loss or core):
        raise ValueError("attenuation requires matching dispersion")

    def leg(p, r):
        kappa = (a["electronic"] * loss + a["core"] * core)[:, None]
        variance = (
            0.0
            if temperature is None
            else correlated_debye_msrd(r, temperature_K=temperature)
        )
        return np.exp(-kappa * r - p**2 * variance)

    return real_space.k_edge_chi(xyz, a[group], d, cubic=True, leg_factor=leg)


def scatter(source, shell, output):
    with np.load(source) as f:
        a = dict(f)
    np.testing.assert_array_equal(a["k"], GRID)
    out = dict(phase_sha256=digest(source), shell=shell)

    def add(name, **kw):
        result = model(a, shell, **kw)
        out[name] = result.full
        out[name + "_single"] = result.single
        out[name + "_residual"] = result.residual
        print(name, result.channels, result.residual.max(), flush=True)

    add("solid")
    if shell in (2, 10):
        add("refined", lmax=14)
        if not np.max(abs(out["solid"] - out["refined"])) < 0.005:
            raise ArithmeticError("partial wave refinement failed")
    if shell == 2 and "omega_Ha" not in a:
        add("small_cell", center=8, neighbor=8)
        dry = dict(loss=False, core=False, temperature=None)
        add("crystal", group="k", center=1, neighbor=1, **dry)
        add("inner", group="p0", center=1, neighbor=1, **dry)
        add("hole", group="p0", neighbor=1, **dry)
        add("screened", group="p0", **dry)
        add("dispersion", **dry)
        add("inelastic", core=False, temperature=None)
        add("lifetime", temperature=None)
        add("no_hole", center=1, neighbor=1)
        add("center_only", neighbor=1)
    np.savez_compressed(output, **out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--shell", type=int, choices=[2, 4, 6, 8, 10])
    ap.add_argument("--optical", type=Path)
    ap.add_argument("--interstitial", action="store_true")
    ap.add_argument("--bins", type=int, default=32)
    ap.add_argument(
        "--dispersion",
        choices=("high_frequency", "thomas_fermi"),
        default="high_frequency",
        help="finite-q pole model for --optical",
    )
    args = ap.parse_args()
    if args.dispersion != "high_frequency" and args.optical is None:
        ap.error("specify --optical for Thomas-Fermi dispersion")
    if args.interstitial and args.optical is None:
        ap.error("--interstitial needs --optical")
    if args.shell is not None and args.optical is not None:
        ap.error("supply --optical when generating phases")
    if args.shell is None:
        prepare(
            args.source,
            args.output,
            optical=args.optical,
            bins=args.bins,
            interstitial=args.interstitial,
            dispersion=args.dispersion,
        )
    else:
        scatter(args.source, args.shell, args.output)
