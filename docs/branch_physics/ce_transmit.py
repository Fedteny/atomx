"""Displaced-mode absorption and phase-averaged film on YAG, no fitted widths.

The stick calculation retains signed Franck–Condon and coordinate integrals.
The continuous susceptibility is an *envelope*: replace each vibronic
branch by a Gaussian having the same first three dipole-strength moments.
There is no phonon lifetime, homogeneous linewidth or experimental convolution.
The host dispersion is a room-temperature proxy at all temperatures.
"""

import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import wofz

from atomx.constants import ALPHA, BOHR_RADIUS_M, BOLTZMANN_EV, HARTREE_CM1, HARTREE_EV
from atomx.embedding import vibronic
from docs.branch_physics import ce_structure

HERE = Path(__file__).resolve().parent
FRANTA = "f5212a73841514069bf0d7fdfc5cbeca7b11216b7d18606503242739644913fc"
KT = BOLTZMANN_EV * HARTREE_CM1 / HARTREE_EV


def extract(path):
    """Read the exact CC0 table of Franta & Mureșan, not an extrapolation."""
    if ce_structure.sha(path) != FRANTA:
        raise ValueError("changed Franta source")
    values = np.loadtxt(path, skiprows=14)
    if not (values.shape == (7048, 3) and np.all(np.diff(values[:, 0]) > 0)):
        raise ValueError("changed YAG record")
    # Retain adjacent knots for interpolation, retaining the author's µm.
    lo, hi = np.searchsorted(values[:, 0], [0.2, 0.6])
    v = values[lo - 1 : hi + 1]
    return dict(
        url="https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/master/database/data/main/Y3Al5O12/nk/Franta.yml",
        doi="10.1364/OME.441088",
        source_sha256=FRANTA,
        source="Franta and Mureșan, Optical Materials Express 11 (2021) 3930–3945, numerical model by Franta via refractiveindex.info",
        rights="CC0 1.0",
        locator="DATA[0], tabulated nk, knots bracketing 0.2–0.6 micrometres",
        sample="undoped YAG 2 mm plate, room temperature, fitted dispersion (not film absorbance)",
        columns=["vacuum_um", "n", "k"],
        numeric_sha256=hashlib.sha256(v.astype("<f8").tobytes()).hexdigest(),
        data=v.tolist(),
    )


@lru_cache(maxsize=1)
def _table():
    d = json.loads((HERE / "ce_transmit_yag.json").read_bytes())
    v = np.asarray(d["data"], dtype="<f8")
    if (
        d["source_sha256"] != FRANTA
        or hashlib.sha256(v.tobytes()).hexdigest() != d["numeric_sha256"]
    ):
        raise ValueError("changed optical constants")
    return v


def index(nm):
    x = np.asarray(nm)
    if x.ndim != 1 or not (
        len(x) and np.isrealobj(x) and np.all((x >= 200) & (x <= 600))
    ):
        raise ValueError("expected a vector of wavelengths in the 200–600 nm table")
    v = _table()
    return np.interp(x * 0.001, v[:, 0], v[:, 1] + 1j * v[:, 2])


def _boltzmann(e, t):
    if not (
        np.isfinite(t) and t >= 0 and np.isfinite(e).all() and np.all(np.diff(e) > 0)
    ):
        raise ValueError("invalid temperature or changed initial order")
    if t == 0:
        return (e == e[0]).astype(float)
    w = np.exp(-(e - e[0]) / (KT * t))
    return w / w.sum()


def oscillator(omega, mass, t, nmax):
    """Thermal ensemble without renormalizing a truncated partition."""
    if not (
        omega > 0
        and mass > 0
        and t >= 0
        and np.isfinite(omega + mass + t)
        and isinstance(nmax, int)
        and 1 <= nmax <= 512
    ):
        raise ValueError("invalid mode")
    z = np.exp(-omega / (KT * t)) if t else 0.0
    if not z**nmax < 1e-14:
        raise ArithmeticError("phonon tail not converged")
    p = (1 - z) * z ** np.arange(nmax)
    q0 = np.sqrt(HARTREE_CM1 / (2 * mass * omega))
    q = np.diag(q0 * np.sqrt(np.arange(1, nmax + 1)), 1)
    return p, q + q.T, q0, q0**2 * (1 + z) / (1 - z)


def branch(gap, gi, gf, k, omega, mass, ensemble, coeff):
    """All energies in cm⁻¹, radial displacements in bohr, mass in m_e.

    The three coefficients represent f(0), Re <A(0),A'> and |A'|² in
    the same Kramers gauge and at the *vertical* photon energy.
    """
    p, q, q0, var = ensemble
    f, b, c = coeff
    if not (k > 0 and gap > 0 and f > 0 and c >= 0 and b * b <= f * c * (1 + 1e-10)):
        raise ValueError("invalid force constant, transition or E1 Gram matrix")
    qi = -gi / k
    qf = -gf / k
    alpha = (qi - qf) / (2 * q0)
    fc = vibronic.fc_matrix(alpha, len(p)).real
    # Extra column supplies q|n_max-1>; no loss of the raising leg.
    x = (fc @ q)[:, :-1] + qi * fc[:, :-1]
    u = fc[:, :-1]
    strengths = (f * u**2 + 2 * b * u * x + c * x**2) * p
    diff = np.subtract.outer(np.arange(len(p) + 1), np.arange(len(p)))
    w = np.bincount((diff + len(p) - 1).ravel(), weights=strengths.ravel())
    zpl = gap + (gi**2 - gf**2) / (2 * k)
    lines = zpl + np.arange(1 - len(p), len(p) + 1) * omega
    # The energy-weighted closure contains the kinetic double commutator.
    # Dropping it loses the oscillator strength of the non-Condon sidebands.
    s0 = f + 2 * b * qi + c * (qi**2 + var)
    s1 = (
        (gap + (gf - gi) * qi) * s0
        + 2 * (gf - gi) * (b + c * qi) * var
        + c * HARTREE_CM1 / (2 * mass)
    )
    errors = [abs(w.sum() / s0 - 1), abs(w @ lines / s1 - 1)]
    if not (
        max(errors) < 1e-10 and np.min(w) >= 0 and w[lines <= 0].sum() < 1e-12 * s0
    ):
        raise ArithmeticError("vibronic closure or positive-frequency failure")
    keep = lines > 0
    w, lines = w[keep], lines[keep]
    center = lines @ w / w.sum()
    sigma = np.sqrt(w @ ((lines - center) ** 2) / w.sum())
    if not (sigma > 0 and center > 9 * sigma):
        raise ArithmeticError("continuous envelope needs separated, broadened bands")
    return dict(
        lines=lines,
        weights=w * lines / gap,
        center=center,
        sigma=sigma,
        area=w.sum() / gap,
        zpl=zpl,
        S=alpha**2,
        closure=max(errors),
    )


def resolved(thermal, mode, temperature_K, *, model="dynamic", ht=False, nmax=128):
    """Build fourteen branches. Do not reuse the parent 295 K probabilities."""
    e = np.asarray(thermal["initial_cm1"])
    nu = np.asarray(thermal["lines_cm1"])
    f = np.asarray(thermal["models"][model]["f"])
    s = np.asarray(mode["slopes_cm1_bohr"])
    k = mode["force_cm1_bohr2"]
    mass = mode["mass_me"]
    omega = np.sqrt(k * HARTREE_CM1 / mass)
    if not (
        e.shape == (7,)
        and s.shape == (9,)
        and nu.shape == f.shape == (7, 2)
        and np.isfinite(f).all()
        and np.all(f > 0)
        and np.allclose(e[:, None] + nu, nu[0], rtol=0, atol=1e-6)
        and np.allclose(nu, mode["lines_cm1"], rtol=0, atol=1e-6)
        and np.allclose(f, mode["f"][model], rtol=0, atol=1e-10)
    ):
        raise ValueError("different optical state or matrix elements")
    if ht:
        cross = np.array(mode["cross"][model])
        square = np.array(mode["square"])
    else:
        cross = square = np.zeros_like(f)
    p = _boltzmann(e - s[:7] ** 2 / (2 * k), temperature_K)
    ensemble = oscillator(omega, mass, temperature_K, nmax)
    result = []
    for i, j in np.ndindex(nu.shape):
        r = branch(
            nu[i, j],
            s[i],
            s[7 + j],
            k,
            omega,
            mass,
            ensemble,
            (f[i, j], cross[i, j], square[i, j]),
        )
        result.append(dict(r, i=i, j=j, population=p[i]))
    return result


def susceptibility(lines, x, density):
    """Causal positive and negative frequency partners, x in cm⁻¹, N in m⁻³.

    f(s)=s G(s) area. Partial fractions of 1/(s²−(x+i0)²) give
    Gaussian Hilbert transforms. The prefactor is N r_e / (π 100²).
    """
    if not (
        density >= 0 and np.isfinite(density) and np.isfinite(x).all() and np.all(x > 0)
    ):
        raise ValueError("invalid concentration or wavenumber")
    out = np.zeros_like(x, dtype=complex)
    for l in lines:
        a = 1 / (np.sqrt(2) * l["sigma"])
        z = l["center"]
        value = wofz((x - z) * a) - wofz((-x - z) * a).conj()
        out += 0.5j * np.sqrt(np.pi) * a * l["population"] * l["area"] * value
    return (density * ALPHA**2 * BOHR_RADIUS_M / (np.pi * 1e4)) * out


def _medium(thermal, mode, temperature_K, nm, ce_per_formula, model, ht):
    substrate = index(nm)
    x = 1e7 / np.asarray(nm)
    if not 0 <= ce_per_formula <= 3:
        raise ValueError("Ce substitution must be per YAG formula unit")
    density = 8 * ce_per_formula / (mode["cell_A"] * 1e-10) ** 3
    spectrum = resolved(thermal, mode, temperature_K, model=model, ht=ht)
    # Do not apply an extra local-field correction to the screened input.
    film = np.sqrt(substrate**2 + susceptibility(spectrum, x, density))
    return substrate, film


def bulk(
    thermal, mode, temperature_K, nm, *, ce_per_formula=0.05, model="dynamic", ht=False
):
    """Increment in the bulk absorption coefficient over blank YAG, cm⁻¹."""
    base, film = _medium(thermal, mode, temperature_K, nm, ce_per_formula, model, ht)
    return 4 * np.pi * (1e7 / np.asarray(nm)) * (film.imag - base.imag)


def stack(nm, film, base, thickness_um, substrate_mm):
    """Air | coherent film | random substrate phase | air at normal incidence.

    Sum round trips between the film stack and back surface, averaging only
    the substrate phase, including its absorption on each traversal. The two
    external media are lossless and identical. See Byrnes, arXiv:1603.02720.
    """
    nm = np.asarray(nm)
    if not (
        film.shape == base.shape == nm.shape
        and np.all(np.isfinite(nm))
        and np.all(nm > 0)
        and thickness_um >= 0
        and substrate_mm > 0
        and np.isfinite(thickness_um + substrate_mm)
        and all(
            np.all((x.real > 0) & (x.imag >= 0) & np.isfinite(x)) for x in (base, film)
        )
    ):
        raise ValueError("invalid film or substrate")
    a = (1 - film) / (1 + film)
    b = (film - base) / (film + base)
    c = (base - 1) / (base + 1)
    z = np.exp(2j * np.pi * film * thickness_um * 1000 / nm)
    d = 1 + a * b * z * z
    r = (a + b * z * z) / d
    back = -(b + a * z * z) / d
    t = (1 + a) * (1 + b) * z / d
    reverse = (1 - a) * (1 - b) * z / d
    p = np.exp(-4 * np.pi * base.imag * substrate_mm * 1e6 / nm)
    denominator = 1 - abs(back * c) ** 2 * p**2
    trans = abs(t * (1 + c)) ** 2 * p / denominator
    refl = abs(r) ** 2 + abs(t * reverse * c) ** 2 * p**2 / denominator
    if not (np.all(trans > 0) and np.all(trans + refl <= 1 + 1e-11)):
        raise ArithmeticError("opaque or non-passive stack")
    return dict(T=trans, R=refl, A=1 - trans - refl)


def simulate(
    thermal,
    mode,
    temperature_K,
    nm,
    thickness_um,
    *,
    substrate_mm=2.0,
    ce_per_formula=0.05,
    model="dynamic",
    ht=False,
):
    """Conditional film optical density. Neither thickness was measured for sample 1."""
    base, film = _medium(thermal, mode, temperature_K, nm, ce_per_formula, model, ht)
    blank = stack(nm, base, base, 0, substrate_mm)
    out = stack(nm, film, base, thickness_um, substrate_mm)
    return dict(
        out,
        blank_T=blank["T"],
        relative_OD=-np.log10(out["T"] / blank["T"]),
        air_OD=-np.log10(out["T"]),
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[2], extract(Path(sys.argv[1])))
