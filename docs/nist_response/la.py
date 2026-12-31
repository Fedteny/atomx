"""Local oxygen coordination in the 84 magnetic states of La IV. See la.md."""

import argparse
import hashlib
import json
from functools import cache
from math import factorial
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import erfc, eval_legendre, lpmv, roots_legendre, spherical_jn, wofz

from atomx.angular.coefficients import ckm
from atomx.constants import BOHR_RADIUS_M, HARTREE_EV
from atomx.numerics import radial_workspace as radial
from atomx.numerics.bspline.dirac_assembly import build_dirac_matrices
from docs.nist_next import la as prior
from docs.nist_p0 import la as ci
from docs.nist_spin import la as base
from docs.non_xas import rixs

HISTORY = Path(prior.__file__).with_suffix(".json")
# Table 1, XRD only, in angstroms. Fractional coordinates from CMU A1-72.
LATTICE = {
    "lco": (3.82, 13.11),
    "lcco": (3.77, 13.20),
    "lsco": (3.77, 13.22),
    "lbco": (3.78, 13.26),
}
Z_LA, Z_O = 0.3606, 0.1828
D1, D2 = (3, 3, 1), (3, 3, 2)
KEYS = tuple(k for j in range(1, 6) for k in base.jk_labels(j))
BASIS = tuple((k, m) for k in KEYS for m in range(-k[2], k[2] + 1))
POL = (-1, 0, 1)


def atomic(ns, history, solver):
    """Reconstruct signed CI vectors. Use the archived external operator only at ns=100."""
    orb, data, eps, holes, e, df = base.setup(ns, 100)
    if ns == 100:
        saved = history["ns100_100Ha"]["external"]
        terms = [
            {
                "blocks": {
                    int(j): np.array(v) / HARTREE_EV
                    for j, v in saved[key]["blocks_eV"].items()
                }
            }
            for key in prior.MODELS[2:]
        ]
        old = history["ns100_100Ha"]["two_free"]
        expected = {k: v["energy_eV"] for k, v in old["levels"].items()}
    elif ns == 80:
        layout = prior.particles(e, 100)
        terms = list(
            prior.external(
                eps, layout, prior.pair_integrals(orb, data, layout)
            ).values()
        )
        terms.append(prior.free_pairs(orb, data, eps, layout))
        old = history["controls"]["ns80_100Ha"]["two_free"]
        expected = old["levels_eV"]
    else:
        raise ValueError("unsupported radial space")
    _, metric = build_dirac_matrices(ns, 3, 0, data)
    indices, g = ci.integrals(orb, data)
    ham, _ = ci.active_hamiltonian(orb, data, eps, indices, g)
    run, levels, states = {}, {}, {}
    for j in range(6):
        pairs, a, _ = base.kernels(orb, data, eps, holes, e, j)
        full, q, _ = ci.union(j, pairs, a, ham, indices, g)
        use = ci.included("VSDT", q)
        h = full[np.ix_(use, use)]
        if j == 0:
            ci.solve(j, pairs, h, q[use], orb, metric[:ns, :ns], run, solver)
            continue
        h = prior.dress(j, pairs, h, terms)
        selected = [
            i for i, (p, hole) in enumerate(pairs) if p in ci.F and hole in ci.P
        ]
        w, c = ci.low_roots(h, selected, solver)
        residual = np.max(np.abs(h @ c - c * w), axis=0)
        gas = [dict(zip(pairs, x[: len(pairs)], strict=True)) for x in c.T]
        props = [base.projections(j, s, orb, metric[:ns, :ns]) for s in gas]
        labels = base.jk_labels(j)
        weights = np.array([[p["J1l"][base.label(k)] for k in labels] for p in props])
        for row, col in zip(*linear_sum_assignment(-weights), strict=True):
            k = labels[col]
            if min(weights[row, col], sum(c[selected, row] ** 2)) <= 0.5 or (
                k in (D1, D2) and props[row]["LS"]["3D"] <= 0.5
            ):
                raise ValueError("unclear gas state")
            levels[k] = dict(
                energy_eV=w[row] * HARTREE_EV - run["ground"]["shift_eV"],
                clear=True,
                J1l_weight=weights[row, col],
                residual_Ha=residual[row],
            )
            states[k] = gas[row]
    drift = max(
        abs(v["energy_eV"] - expected[base.label(k)]) for k, v in levels.items()
    )
    if not drift <= 1e-8:
        raise ValueError("changed gas levels")
    pool = [p for p in e if p[1] in (1, -2, 3, -4)]
    pole, _, _ = rixs.root(orb, data, eps, pool, 2, 1)
    source = emission(pole, states, orb, data)

    def weight(k):
        return (
            np.sum(
                [np.sum(source[i] ** 2) for i, (key, _) in enumerate(BASIS) if k == key]
            )
            * (rixs.INCIDENT - levels[k]["energy_eV"]) ** 3
        )

    ratio = weight(D1) / weight(D2)
    ci.check(ratio / old["decay"]["ratio"] - 1, "bare branching ratio")
    gas_record = dict(
        df=df,
        ground=run["ground"],
        drift_eV=drift,
        ratio=ratio,
        levels={base.label(k): v for k, v in levels.items()},
    )
    w = np.array([levels[k]["energy_eV"] for k, _ in BASIS])
    return gas_record, w, source, project(states, orb, data)


def emission(pole, states, orb, data):
    """Signed emission to each magnetic state, indexed by incoming m and outgoing q."""
    dip = {
        (h, c): base.radial_eL(*orb[h], *orb[c], data, L=1)
        for h in ((4, 1), (4, -2), *ci.P)
        for c in prior.CORE
    }
    out = np.zeros((len(BASIS), 3, 3))
    for k in KEYS:
        j = k[2]
        if j > 2:
            continue
        # Compute the reduced coefficient from the independent m=0 tensor.
        amp = np.zeros(3)
        for (p, c), a in pole.items():
            for h in ((4, 1), (4, -2), *ci.P):
                if (p, h) in states[k]:
                    coeff = states[k][p, h] * a * dip[h, c]
                    for i, q in enumerate(POL):
                        amp[i] += coeff * rixs.coupling(p[1], c[1], h[1], j, q)
        ref = np.array([rixs.clebsch_gordan(2, 0, 2, 2 * q, 2 * j, 2 * q) for q in POL])
        reduced = (amp @ ref) / (ref @ ref)
        ci.check(amp - ref * reduced, "E1 tensor phase")
        for a, m in enumerate(POL):
            for b, q in enumerate(POL):
                if abs(m + q) <= j:
                    out[BASIS.index((k, m + q)), a, b] = reduced * rixs.clebsch_gordan(
                        2, 2 * m, 2, 2 * q, 2 * j, 2 * (m + q)
                    )
    return out


def project(states, orb, data):
    """Combine all radial virtuals at fixed (root, particle κ, hole)."""
    composite = {}
    for root, s in states.items():
        for (p, h), c in s.items():
            if h in ci.P and p[1] in (3, -4):
                key = (root, p[1], h)
                if key not in composite:
                    composite[key] = np.zeros_like(orb[p])
                composite[key] += c * np.asarray(orb[p])

    def grid(f):
        return np.array(radial.eval_orbital_pair(*f, data)).reshape(2, -1)

    ps = prior.spins([(i, k) for i, (_, k, _) in enumerate(composite)])
    hs = prior.spins(ci.P)
    u = np.zeros((len(ps), len(hs), len(BASIS)))
    keys = tuple(composite)
    for a, (i, k, mp) in enumerate(ps):
        root, _, h = keys[i]
        j = root[2]
        for b, (*key, mh) in enumerate(hs):
            m = (mp - mh) // 2
            if tuple(key) == h and abs(m) <= j:
                u[a, b, BASIS.index((root, m))] = rixs.tensor(k, h[1], j, m, mp)
    r, w = radial.workspace_arrays(data)
    p = np.stack([grid(f) for f in composite.values()])
    h = np.stack([grid(orb[x]) for x in ci.P])
    return (
        r.ravel(),
        w.ravel(),
        u,
        (tuple(ps), p),
        (tuple((ci.P.index((n, k)), k, m) for n, k, m in hs), h),
    )


def cage(a, c):
    """Cartesian La-to-O vectors in bohr, from the I4/mmm 4c and 4e sites."""
    if not np.isfinite([a, c]).all() or a <= 0 or c <= 0:
        raise ValueError("invalid lattice")
    planar = [(x, y, 0.5 - Z_LA) for x, y in ((0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.5))]
    apical = [(x, y, 0.5 - Z_O - Z_LA) for x in (0.5, -0.5) for y in (0.5, -0.5)]
    frac = np.array([(0, 0, Z_O - Z_LA), *planar, *apical])
    return frac * np.array([a, a, c]) / (1e10 * BOHR_RADIUS_M)


DABAX = "https://raw.githubusercontent.com/oasys-kit/DabaxFiles/main/f0_WaasKirf.dat"
DABAX_SHA = "8294958f03aad421c9e65e6fdd0cc943f6f7a13d0d09d6f3f74fd894b5ead1e7"


def oxygen_data(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DABAX_SHA:
        raise ValueError("changed DABAX file")
    lines = raw.decode("ascii").splitlines()
    i = lines.index("#S  8  O2-")
    if lines[i + 1] != "#N 11" or lines[i + 2].split()[1:] != [
        "a1",
        "a2",
        "a3",
        "a4",
        "a5",
        "c",
        "b1",
        "b2",
        "b3",
        "b4",
        "b5",
    ]:
        raise ValueError("unexpected scattering factor conventions")
    row = np.array(lines[i + 3].split(), float)
    if len(row) != 11 or np.any(row <= 0):
        raise ValueError("invalid O2- scattering factor")
    return row


def penetration(r, radius, row, n):
    """Legendre coefficients of the finite extent correction to a point ion."""
    roots, weights = roots_legendre(n)
    u = (roots + 1) / 2
    beta = 2 * np.pi * BOHR_RADIUS_M * 1e10 / np.sqrt(row[6:])
    result = {l: [] for l in (0, 2, 4, 6)}
    for dist in dict.fromkeys(radius):
        big = np.maximum(dist, r)[:, None]
        small = np.minimum(dist, r)[:, None]
        d = big - small + 2 * u * small
        # cos(theta) in distance coordinates without subtracting nearly equal squares.
        z = 1 - 2 * u * (1 - (1 - u) * small / big)
        projected = (
            -sum(a * erfc(b * d) for a, b in zip(row[:5], beta, strict=True))
            * weights
            / (2 * big)
        )
        for l in result:
            value = (2 * l + 1) * np.sum(eval_legendre(l, z) * projected, axis=1)
            if l == 0:
                value += np.dot(row[:5], erfc(beta * dist)) / dist
            result[l].append(value)
    unique = list(dict.fromkeys(radius))
    idx = [unique.index(s) for s in radius]
    return {l: np.stack(f)[idx] for l, f in result.items()}


def transform_grid(r, row, n):
    # Tabulated s = sin(theta)/lambda in inverse Angstrom; q = 4 pi s.
    nodes, weights = roots_legendre(n)
    s = 3 * (nodes + 1)
    scale = 4 * np.pi * BOHR_RADIUS_M * 1e10
    q = s * scale
    form = 10 + np.sum(row[:5, None] * np.expm1(-row[6:, None] * s**2), axis=0)
    weights = weights * form * scale * 6 / np.pi
    bessel = {l: spherical_jn(l, q[:, None] * r) for l in (0, 2, 4, 6)}
    bessel[0] -= 1
    return q, weights, bessel


def oxygen_field(r, xyz, row=None, n=64, raw_charge=False, *, fourier=None):
    """Racah harmonics, eV. Remove the origin value as a gauge, including for r>R."""
    if (raw_charge and row is None) or (fourier is not None and row is not None):
        raise ValueError("incompatible ligand charge prescription")
    radius = np.linalg.norm(xyz, axis=1)
    if xyz.shape != (9, 3) or not np.all(radius > 0):
        raise ValueError("need all nine oxygen positions")
    phi = np.arctan2(xyz[:, 1], xyz[:, 0])
    z = xyz[:, 2] / radius
    large = np.maximum(radius[:, None], r)
    ratio = np.minimum(radius[:, None], r) / large
    correction = penetration(r, radius, row, n) if row is not None else {}
    charge = row[:6].sum() - 8 if raw_charge else 2.0
    values = {}
    for rank in (0, 2, 4, 6):
        g = ratio**rank / large
        if rank == 0:
            g -= 1 / radius[:, None]
        if fourier is not None:
            qgrid, weights, bessel = fourier
            coeff = spherical_jn(rank, radius[:, None] * qgrid) * weights
            g = -8 * g + (2 * rank + 1) * (coeff @ bessel[rank])
        else:
            g = charge * g + correction.get(rank, 0)
        for q in range(-rank, rank + 1):
            m = abs(q)
            leg = np.sqrt(factorial(rank - m) / factorial(rank + m)) * lpmv(m, rank, z)
            c = leg * np.exp(-1j * q * phi) * ((-1) ** m if q < 0 else 1)
            v = HARTREE_EV * (c @ g)
            ci.check(v.imag, "reflection symmetry")
            if q % 4:
                ci.check(v, "fourfold symmetry")
            else:
                values[rank, q] = v.real
    return values


@cache
def harmonics(spins, rank, q):
    # The CI angular convention carries a global minus in ckm, including k=0.
    # Undo that minus for the single electrostatic vertex.
    spin = list(dict.fromkeys((k, m) for _, k, m in spins))
    index = np.array([spin.index((k, m)) for _, k, m in spins])
    matrix = np.array(
        [[-ckm(k, m, l, n, rank, 2 * q) for l, n in spin] for k, m in spin]
    )
    return matrix[np.ix_(index, index)]


def one_body(orbitals, w, values):
    spins, f = orbitals
    ids = np.array([i for i, _, _ in spins])
    radial_index = np.ix_(ids, ids)
    result = np.zeros((len(spins), len(spins)))
    for (rank, q), v in values.items():
        angular = harmonics(spins, rank, q)
        if np.any(angular):
            rad = sum((b * (v * w)) @ b.T for b in (f[:, 0], f[:, 1]))
            result += rad[radial_index] * angular
    ci.check(result - result.T, "oxygen potential")
    return result


def particle_hole(u, p, sp, h, sh):
    """Project (v_p ⊗ S_hᵀ − S_p ⊗ v_hᵀ) retaining the radial metric."""

    def transform(left, right):
        return np.einsum("ia,abk,bj->ijk", left, u, right, optimize=True)

    image = transform(p, sh) - transform(sp, h)
    return u.reshape(-1, u.shape[-1]).T @ image.reshape(-1, u.shape[-1])


def multipoles(
    basis, a, c, row=None, n=64, raw_charge=False, *, fourier=None, decomposition=None
):
    r, w, u, p, h = basis
    sp = one_body(p, w, {(0, 0): np.ones_like(r)})
    sh = one_body(h, w, {(0, 0): np.ones_like(r)})
    ci.check(sh - np.eye(len(sh)), "hole overlap")
    ci.check(particle_hole(u, sp, sp, sh, sh), "constant potential cancellation")
    field = oxygen_field(r, cage(a, c), row, n, raw_charge, fourier=fourier)
    blocks = {}
    magnetic = np.array([m for _, m in BASIS])
    for rank in (0, 2, 4, 6):
        part = {k: v for k, v in field.items() if k[0] == rank}
        vp, vh = one_body(p, w, part), one_body(h, w, part)
        x = particle_hole(u, vp, sp, vh, sh)
        if rank == 0 and decomposition is not None:
            i = BASIS.index((D1, 0))
            s = u[:, :, i]
            particle = np.sum(s * (vp @ s @ sh))
            hole = np.sum(s * (sp @ s @ vh))
            ci.check(particle - hole - x[i, i], "scalar contribution")
            decomposition.update(
                f_eV=particle,
                p_eV=hole,
                net_eV=particle - hole,
                weight=np.sum(s * (sp @ s @ sh)),
            )
        ci.check(x - x.T, "ligand field")
        ci.check(x[(magnetic[:, None] - magnetic) % 4 != 0], "C4 selection")
        if rank:
            ci.check(np.trace(x), "anisotropic trace")
        else:
            for key in KEYS:
                inds = [i for i, (k, _) in enumerate(BASIS) if k == key]
                b = x[np.ix_(inds, inds)]
                ci.check(b - np.eye(len(b)) * b[0, 0], "scalar M degeneracy")
        blocks[rank] = (x + x.T) / 2
    return blocks


def retarded(x, h, width, amplitudes):
    """Analytic Gaussian convolution of a retarded resolvent, keeping complex residues."""
    if (
        np.any(width <= 0)
        or not np.all(np.diff(x) > 0)
        or not np.allclose(h, h.T.conj(), atol=1e-11, rtol=0)
    ):
        raise ValueError("invalid linewidth, axis or Hamiltonian")
    kernel = h - 1j * np.diag(width)
    poles, right = np.linalg.eig(kernel)
    if not np.max(poles.imag) < 0:
        raise ArithmeticError("noncausal energies")
    ci.check(kernel @ right - right * poles, "non-Hermitian residual")
    residue = (amplitudes.conj().T @ right).T * np.linalg.solve(right, amplitudes)
    norm = np.sum(np.abs(amplitudes) ** 2, axis=0)
    if not norm.sum() > 0:
        raise ValueError("empty emission source")
    ci.check((residue.sum(axis=0) - norm) / norm.sum(), "response sum rule")
    sigma = rixs.FWHM / np.sqrt(8 * np.log(2))
    profile = (wofz((x[:, None] - poles) / (sigma * np.sqrt(2))) @ residue).real / (
        sigma * np.sqrt(2 * np.pi)
    )
    if np.min(profile) < -1e-11 * norm.sum():
        raise ArithmeticError("negative intensity")
    return profile


def line_shape(x, h, source, *, all_j2=False):
    levels, vec = np.linalg.eigh(h)
    if levels[0] <= 0 or levels[-1] >= rixs.INCIDENT:
        raise ValueError("invalid energy loss")
    ci.check(h @ vec - vec * levels, "multiplet residual")
    dipoles = source.copy()
    if not all_j2:
        dipoles[[key not in (D1, D2) for key, _ in BASIS]] = 0
    src = dipoles.reshape(len(h), 9)
    weighted = vec @ (((rixs.INCIDENT - levels) ** 1.5)[:, None] * (vec.T @ src))
    width = np.array([rixs.GAMMA[0 if key == D1 else 1] for key, _ in BASIS])
    profiles = retarded(x, h, width, weighted).reshape(len(x), 3, 3).sum(axis=-1)
    ci.check((profiles[:, 0] - profiles[:, 2]) / profiles.max(), "time reversal")
    return profiles


def compare(x, y, profile):
    if (
        len(x) != 214
        or x.shape != y.shape
        or x.shape != profile.shape
        or not np.isfinite([x, y, profile]).all()
        or np.ptp(y) <= 0
        or np.ptp(profile) <= 0
        or np.any(y < 0)
        or not np.all(np.diff(x) > 0)
    ):
        raise ValueError("changed RIXS window")
    observed = y / rixs.trapezoid(y, x)
    values = profile / rixs.trapezoid(profile, x)
    err = values - observed
    return dict(
        r=np.corrcoef(values, observed)[0, 1], R=(err @ err) / (observed @ observed)
    )


def entrance(h, source, target):
    """Energy moments of the Hermitian final-state problem for the specified source."""
    a = source.copy()
    a[[key != target for key, _ in BASIS]] = 0
    a = a.reshape(len(h), 9)
    norms = np.sum(a * a)
    mean = np.sum(a * (h @ a)) / norms
    spread = np.linalg.norm(h @ a - a * mean) / np.sqrt(norms)
    return mean, spread


def observe(h, source, x, y, tag, *, extended=False):
    profile = line_shape(x, h, source)
    d1, sigma = entrance(h, source, D1)
    d2, _ = entrance(h, source, D2)
    _, obs, uncertainty = rixs.FILMS[tag]
    item = dict(
        d1_eV=d1,
        d1_error_eV=d1 - obs,
        d1_sigma_eV=sigma,
        within=bool(abs(d1 - obs) <= uncertainty),
        d2_minus_d1_eV=d2 - d1,
        absolute=compare(x, y, profile.mean(axis=1)),
    )
    if extended:
        levels, u = np.linalg.eigh(h)
        ids = [i for i, (k, _) in enumerate(BASIS) if k == D1]
        weights = np.sum(u[ids] ** 2, axis=0) / 3
        ci.check(levels @ weights - d1, "D1 projected moment")
        ci.check(np.sqrt(((levels - d1) ** 2) @ weights) - sigma, "D1 variance")
        flipped = source.copy()
        flipped[[key == D2 for key, _ in BASIS]] *= -1
        delta = profile - line_shape(x, h, flipped)
        cancellation = ci.check(
            delta.sum(axis=1) / profile.sum(axis=1).max(), "orientation trace"
        )
        item.update(
            d2_flip=dict(
                average_relative=cancellation,
                along_c_relative=np.max(abs(delta[:, 1])) / profile[:, 1].max(),
                in_plane_relative=np.max(abs(delta[:, 0])) / profile[:, 0].max(),
            ),
            levels_eV=levels.tolist(),
            d1_weights=weights.tolist(),
            along_c=compare(x, y, profile[:, 1]),
            in_plane=compare(x, y, profile[:, 0]),
            all_j2=compare(x, y, line_shape(x, h, source, all_j2=True).mean(axis=1)),
            normalized_profile=(
                profile.sum(axis=1) / rixs.trapezoid(profile.sum(axis=1), x)
            ).tolist(),
        )
    return item


def one_film(tag, raw, gas, row, history, *, coarse=False, grids=None):
    _, w, source, basis = gas
    a, c = LATTICE[tag]
    meta, x, y = raw
    old = history["films"]["scans"][tag]
    if any(meta[k] != old[k] for k in ("id", "sha256", "data_sha256")):
        raise ValueError("RIXS raw data drift")
    result = {k: meta[k] for k in ("id", "sha256", "data_sha256")}
    result.update(
        a_A=a,
        c_A=c,
        oxygen_radius_A=(
            np.linalg.norm(cage(a, c), axis=1) * BOHR_RADIUS_M * 1e10
        ).tolist(),
    )
    atom = np.diag(w)
    if not coarse:
        bare = observe(atom, source, x, y, tag)
        for k in ("r", "R"):
            ci.check(
                bare["absolute"][k] - old["scores"]["two_free"]["absolute"][k],
                "zero-field doublet",
            )
        result["atom"] = bare
    for name, cloud in (("point", None), ("finite", row)):
        components = {}
        blocks = multipoles(basis, a, c, cloud, decomposition=components)
        h = atom + sum(blocks.values())
        if coarse:
            result[name] = dict(
                d1_eV=entrance(h, source, D1)[0],
                levels_eV=np.linalg.eigvalsh(h).tolist(),
            )
            continue
        data = observe(h, source, x, y, tag, extended=True)
        data["scalar_components"] = components
        data["scalar"] = observe(atom + blocks[0], source, x, y, tag)
        ci.check(data["scalar"]["d1_eV"] - data["d1_eV"], "spherical centroid")
        data["operator_norm_eV"] = {
            str(k): np.linalg.norm(v, ord=2) for k, v in blocks.items()
        }
        data["xrd_corners"] = {}
        for da in (-0.01, 0.01):
            for dc in (-0.01, 0.01):
                shifted = atom + sum(multipoles(basis, a + da, c + dc, cloud).values())
                data["xrd_corners"][f"{da:+.2f},{dc:+.2f}"] = observe(
                    shifted, source, x, y, tag
                )
        if cloud is not None:
            refined = multipoles(basis, a, c, cloud, n=128)
            drift = np.linalg.norm(sum(refined.values()) - sum(blocks.values()), ord=2)
            if drift > 1e-4:
                raise ArithmeticError("unconverged finite-ion quadrature")
            data["quad_error_eV"] = drift
            t1, t2 = [sum(multipoles(basis, a, c, fourier=t).values()) for t in grids]
            data["fourier_quad_error_eV"] = np.linalg.norm(t1 - t2, ord=2)
            data["fourier_change_eV"] = np.linalg.norm(t1 - sum(blocks.values()), ord=2)
            data["band_limited"] = observe(atom + t1, source, x, y, tag)
            if data["fourier_quad_error_eV"] > 1e-4:
                raise ArithmeticError("unconverged reciprocal quadrature")
            raw_h = atom + sum(multipoles(basis, a, c, cloud, raw_charge=True).values())
            data["tabulated_charge"] = observe(raw_h, source, x, y, tag)
        result[name] = data
    return result


def summary(scans, history, name):
    if scans.keys() != rixs.FILMS.keys():
        raise ValueError("need all four films")
    data = {k: v[name] for k, v in scans.items()}
    mae = np.mean([abs(v["d1_error_eV"]) for v in data.values()])
    order = ["lcco", "lsco", "lbco"]
    intervals = np.diff([data[k]["d1_eV"] for k in order])
    bounds = [[f["d1_eV"] for f in data[k]["xrd_corners"].values()] for k in order]
    against = {}
    for case in ("two_free", "core", "TDA", "LaAlO3_transfer"):
        scores = [
            (
                data[k]["absolute"],
                history["films"]["scans"][k]["scores"][case]["absolute"],
            )
            for k in scans
        ]
        against[case] = dict(
            smaller_mae=bool(mae < history["films"]["summary"][case]["mae_d1_eV"]),
            higher_r=bool(all(x["r"] > y["r"] for x, y in scores)),
            lower_R=bool(all(x["R"] < y["R"] for x, y in scores)),
        )
    return dict(
        mae_d1_eV=mae,
        all_within=all(v["within"] for v in data.values()),
        mean_r=np.mean([v["absolute"]["r"] for v in data.values()]),
        mean_R=np.mean([v["absolute"]["R"] for v in data.values()]),
        doped_steps_eV=intervals.tolist(),
        doped_order=bool(np.all(intervals < 0)),
        ordered_at_corners=bool(
            min(bounds[0]) > max(bounds[1]) and min(bounds[1]) > max(bounds[2])
        ),
        against=against,
    )


def sources():
    root = HISTORY.resolve().parents[2]
    paths = [
        Path(__file__),
        HISTORY,
        Path(radial.__file__),
        root / "src/atomx/constants.py",
        root / "src/atomx/angular/coefficients.py",
        root / "src/atomx/properties/transitions/multipole.py",
        root / "src/atomx/methods/dirac_fock.py",
        root / "src/atomx/numerics/bspline/dirac_assembly.py",
    ]
    return prior.sources() | {
        str(path.resolve().relative_to(root)): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in paths
    }


def report(asd, dabax, solver="davidson"):
    initial = sources()
    history = json.loads(HISTORY.read_bytes())
    if prior.sources() != history["source_sha256"]:
        raise ValueError("changed atomic sources")
    table = base.read_asd(asd)
    row = oxygen_data(dabax)
    raw = rixs.films(rixs.records())
    results = {}
    for ns in (80, 100):
        gas = atomic(ns, history, solver)
        atom = gas[0]
        atom["score"] = base.score(
            {k: atom["levels"][base.label(k)] for k in KEYS}, table
        )
        grids = (
            None
            if ns == 80
            else [transform_grid(gas[3][0], row, n) for n in (1024, 1536)]
        )
        films = {
            tag: one_film(
                tag, raw[tag], gas, row, history, coarse=(ns == 80), grids=grids
            )
            for tag in LATTICE
        }
        results[str(ns)] = dict(atom=atom, films=films)
    main, control = results["100"]["films"], results["80"]["films"]
    checks = {}
    for case in ("point", "finite"):
        diff = max(
            np.max(
                np.abs(
                    np.array(main[t][case]["levels_eV"]) - control[t][case]["levels_eV"]
                )
            )
            for t in main
        )
        shift = max(
            abs(main[t][case]["d1_eV"] - control[t][case]["d1_eV"]) for t in main
        )
        if not max(diff, shift) <= 0.01:
            raise ArithmeticError("unconverged ligand levels")
        checks[case] = dict(
            max_level_change_eV=diff,
            max_d1_change_eV=shift,
            **summary(main, history, case),
        )
    checks["finite"]["frequency_control"] = bool(
        max(x["finite"]["fourier_change_eV"] for x in main.values()) <= 0.001
    )
    if initial != sources():
        raise ValueError("sources changed during solve")
    return dict(
        baseline="d1e0ec1a",
        solver=solver,
        source_sha256=initial,
        NIST_url=base.SOURCE,
        NIST_sha256=base.TSV_SHA,
        DABAX_url=DABAX,
        DABAX_sha256=DABAX_SHA,
        tabulated_O_electrons=sum(row[:6]),
        lattice_doi="10.1038/s41598-026-74863-z",
        prototype="https://som.web.cmu.edu/StructuresAppendix.pdf#page=72",
        fractional_z=dict(La=Z_LA, O=Z_O),
        summary=checks,
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asd", type=Path)
    parser.add_argument("dabax", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--solver", choices=("davidson", "dense"), default="davidson")
    args = parser.parse_args()
    data = report(args.asd, args.dabax, args.solver)
    args.output.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(data["summary"])
