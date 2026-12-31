"""A local, conditional bending ablation on the frozen Cu six-leg spectrum."""

import argparse
import hashlib
import inspect
import itertools
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import numpy as np
from scipy.linalg import expm
from scipy.special import roots_laguerre, spherical_jn, spherical_yn

from atomx.constants import BOHR_RADIUS_M
from atomx.scattering import debye, real_space
from scripts import cu_k_aps as aps
from scripts import cu_k_temperature as series
from scripts import excited_cu_score as foil
from scripts import tier2_cu_shells as shells
from scripts.cu_k_lapw import RMT

DOCS = Path(__file__).resolve().parents[1] / "docs"
BASE = DOCS / "spectra_tier2/exafs/six_temperatures.csv"
FOCUS = DOCS / "spectra_tier2/diagnostics/focus.json"
ARCHIVE = DOCS / "cu_k_solid/results.npz"
EXPECTED = {
    BASE.name: "118634ce46959cb649560e60afb175bde7d9754f242f7a0fbd59f11837e4a3f9",
    FOCUS.name: "f1f7dc935e782a938000ef28eba143b616a287dc5425bb703942b734644b31fd",
    ARCHIVE.name: "44f0f23603b03c3f435d91284ed7f059e27d54b62776105fecf9082884b40ab5",
}
R = 3.615 / np.sqrt(2.0)
DIAMETER = 2 * RMT * BOHR_RADIUS_M * 1e10
K = foil.GRID
# Labels are positions on the line, measured in nearest-neighbor spacings.
# Start label is the absorbing site. The final return to it is implicit.
PATHS = (
    (0, 2),
    (0, 1, 2),
    (0, 2, 1),
    (0, 1, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (1, 0, 1, 2),
    (1, 2, 1, 0),
)
NAMES = (
    "direct",
    "end3",
    "end3_reverse",
    "end4",
    "mid3",
    "mid3_reverse",
    "mid4",
    "mid4_reverse",
)


def multiplicities():
    """Enumerate paths with both extreme points visited, modulo rigid rotations."""
    xyz, shell = shells.sites(8)
    sites = {tuple(x) for x in xyz}
    counts = Counter()
    for direction in xyz[shell == 2]:
        for source in (0, 1):
            # Unoriented endpoint pairs when the absorber is at the midpoint.
            if source == 1 and tuple(direction) < tuple(-direction):
                continue
            if not all(tuple((j - source) * direction) in sites for j in range(3)):
                raise ValueError("missing collinear site")
            for n in (2, 3, 4):
                for interior in itertools.product(range(3), repeat=n - 1):
                    path = (source, *interior)
                    legs = abs(np.diff((*path, source)))
                    if 0 in path and 2 in path and legs.min() > 0 and legs.sum() == 4:
                        counts[path] += 1
    if set(counts) != set(PATHS):
        raise ValueError("incomplete set of collinear paths")
    return np.array([counts[q] for q in PATHS])


def thermal(temp):
    one, two = debye.correlated_debye_msrd([R, 2 * R], temperature_K=temp)
    var = one - two / 4
    if not var > 0:
        raise ValueError("invalid transverse variance")
    for path in PATHS:
        points = np.outer(path, [0.0, 0.0, R])
        longitudinal = debye.correlated_debye_path_msrd(points, temperature_K=temp)
        np.testing.assert_allclose(longitudinal, two, rtol=0, atol=1e-12)
    return var, two


def source(archive, lmax=12):
    """Only electronic input, independent of experimental data and earlier spectra."""
    if foil.sha256(Path(archive)) != EXPECTED[ARCHIVE.name]:
        raise ValueError("electronic input digest changed")
    with np.load(archive) as f:
        np.testing.assert_array_equal(K, f["ip16_32_k"])
        # Site phases ordered absorber, nearest neighbor, far endpoint.
        d = np.stack(
            [f["ip16_32_p_" + key][:, : lmax + 1] for key in ("16_0", "16_2", "1_0")],
            axis=1,
        )
        return f["ip16_32_p"], d, f["ip16_32_electronic"] + f["ip16_32_core"]


@lru_cache(maxsize=2)
def _axial_coefficients(lmax):
    """U(+z) preserves m. Keep both signs of m by reflection symmetry."""
    rank = np.arange(2 * lmax + 1)
    coeff = real_space._translation_coefficients(lmax)
    out = []
    for m in range(lmax + 1):
        ell = np.arange(m, lmax + 1)
        index = ell * (ell + 1) + m
        rows = index[:, None] * (lmax + 1) ** 2 + index
        table = coeff[rows.ravel()][:, rank * (rank + 1)]
        out.append(table.multiply(np.sqrt((2 * rank + 1) / (4 * np.pi))).tocsr())
    return tuple(out)


def _rotations(theta, lmax):
    """Columns -1,0,1 of real D_y(theta) and D_y(2 theta) in every ell."""
    size = lmax + 1
    turns = np.zeros((2, size, len(theta), size, 3))
    turns[:, 0, :, 0, 1] = 1
    for ell in range(1, size):
        m = np.arange(-ell, ell)
        ladder = np.diag(0.5 * np.sqrt((ell - m) * (ell + m + 1)), 1)
        rotation = expm(theta[:, None, None] * (ladder - ladder.T))
        if ell == 1:
            p_turn = rotation
        right = rotation[:, :, ell - 1 : ell + 2]
        turns[0, : ell + 1, :, ell] = right[:, ell:].transpose(1, 0, 2)
        turns[1, : ell + 1, :, ell] = (rotation[:, ell:] @ right).transpose(1, 0, 2)
    return turns, p_turn


def waves(bends, p, d, decay, *, rotation=None):
    """Ordered p-channel traces [bend,path,k] including each reciprocal partner.

    The unrotated triangle is in the xz plane, with spherical site phases.
    In a leg's axial frame the first translation has only the three source
    m values. Rotation before the second leg restores all m. The fixed
    PATHS use at most two legs per half of a return, so these three input
    columns of each Wigner d matrix suffice. Explicit rotations retain the
    Cartesian reference, which also evaluates each reverse independently.
    """
    if rotation is not None:
        return _cartesian_waves(bends, p, d, decay, rotation=rotation)
    x = np.asarray(bends, dtype=float)
    decay = np.asarray(decay)
    length = np.hypot(x, R)
    if not np.all(length >= DIAMETER) or 2 * R < DIAMETER:
        raise ValueError("overlapping on-path spheres")
    nk, nx, size = len(p), len(x), d.shape[-1]
    if size < 2:
        raise ValueError("p-channel bending requires lmax >= 1")
    turns, p_turn = _rotations(np.arctan2(x, R), size - 1)
    first, second = turns
    tables = _axial_coefficients(size - 1)
    rank = np.arange(2 * size - 1)[:, None, None]
    arg = np.asarray(p)[:, None] * np.r_[length, 2 * R]
    h = (spherical_jn(rank, arg) + 1j * spherical_yn(rank, arg)).reshape(len(rank), -1)

    def axial(m):
        block = (tables[m] @ h).T.reshape(nk, nx + 1, size - m, size - m)
        return np.ascontiguousarray(block)

    # X=0→1, Y=1→2, F=0→2. In their own frames an incident p
    # multiplet reaches every ell, with m equal to the source index.
    low = [axial(0), axial(1)]
    q = np.zeros((nk, nx, size, 3), complex)
    f = np.zeros((nk, 1, size, 3), complex)
    for a, m in enumerate((1, 0, 1)):
        q[:, :, m:, a] = low[m][:, :-1, :, 1 - m]
        f[:, :, m:, a] = low[m][:, -1:, :, 1 - m]
    t0, t1, t2 = (0.5 * np.expm1(2j * d)).transpose(1, 0, 2)[:, :, None, :, None]
    parity = (-1.0) ** (np.arange(size) + 1)
    backward = q * parity[:, None]
    direct = np.sum(f * t2 * f, axis=(2, 3))
    end3 = np.zeros((nk, nx), complex)
    end4 = np.zeros_like(end3)
    mid3 = np.zeros_like(end3)
    mid4 = np.zeros_like(end3)
    incoming = t1 * q
    # Return from one outer site to the midpoint. Axial propagation
    # preserves each incident m throughout this two-leg excursion.
    excursion = np.zeros_like(q)
    launched = t1 * backward
    excursion[..., 1:2] = low[0][:, :-1] @ launched[..., 1:2]
    excursion[:, :, 1:, :1] = low[1][:, :-1] @ launched[:, :, 1:, :1]
    excursion[..., 2] = excursion[..., 0]
    opposite = excursion * parity[:, None]
    p_twice = p_turn @ p_turn
    for m in range(size):
        # y→-y exchanges ±m and source ±1. Their complete traces agree.
        scale = 1 if m == 0 else 2
        u = low[m] if m < 2 else axial(m)
        sl = slice(m, size)
        # End returns meet in the Y frame. The bend angle from X to Y
        # is 2 theta. Trace uses an ordinary transpose, never conjugation.
        a = u[:, :-1] @ (second[m, :, sl] * incoming[:, :, sl])
        fp = (first[m, :, sl] * f[:, :, sl]) @ p_turn
        ta = t2[:, :, sl] * a
        end3 += scale * (fp * ta).sum(axis=(2, 3))
        end4 += scale * (a * ta).sum(axis=(2, 3))
        # Midpoint triangle in the F frame. Reflection z→-z exchanges
        # X^T and Y, with lm sign (-1)^(ell+m) on both source and target.
        left = (first[m, :, sl] * backward[:, :, sl]) @ p_turn.swapaxes(-2, -1)
        left *= t1[:, :, sl]
        right = left * (-1.0) ** (np.arange(m, size)[:, None] + m + np.array([0, 1, 0]))
        mid3 += scale * (right * (u[:, -1:] @ left)).sum(axis=(2, 3))
        if m < 2:
            # Revisit the absorbing atom after an excursion to each end.
            angle = second[m, :, sl] * (-1.0) ** (m + np.array([-1, 0, 1]))
            other = (angle * opposite[:, :, sl]) @ p_twice[..., m + 1 : m + 2]
            mid4 += scale * (
                excursion[:, :, sl, m + 1] * t0[:, :, sl, 0] * other[..., 0]
            ).sum(axis=2)
    center = np.exp(2j * d[:, 0, 1])[:, None] / 3
    direct *= center * np.exp(-4 * R * decay[:, None])
    triangle = center * np.exp(-2 * (length + R) * decay[:, None])
    end3 *= triangle
    mid3 *= triangle
    quad = center * np.exp(-4 * length * decay[:, None])
    end4 *= quad
    mid4 *= quad
    # Reciprocity makes the reverse trace equal, including its phase.
    returns = np.stack(
        (np.broadcast_to(direct, end3.shape), end3, end3, end4, mid3, mid3, mid4, mid4),
        axis=1,
    ).transpose(2, 1, 0)
    if not np.isfinite(returns).all():
        raise ArithmeticError("nonfinite return")
    return returns


def _cartesian_waves(bends, p, d, decay, *, rotation=None):
    """Complex ordered return for each bending radius, path and momentum."""
    x = np.asarray(bends)
    pts = np.zeros((len(x), 3, 3))
    pts[:, :, 2] = [0, R, 2 * R]
    pts[:, 1, 0] = x
    if rotation is not None:
        pts = pts @ rotation
    pairs = list(itertools.permutations(range(3), 2))
    steps = np.stack([pts[:, j] - pts[:, i] for i, j in pairs], axis=1)
    if not np.all(np.linalg.norm(steps, axis=-1) >= DIAMETER):
        raise ValueError("overlapping on-path spheres")
    vectors, idx = np.unique(steps.reshape(-1, 3), axis=0, return_inverse=True)
    idx = idx.reshape(len(x), len(pairs))
    paths = []
    for path in PATHS:
        legs = [pairs.index(pair) for pair in itertools.pairwise((*path, path[0]))]
        length = np.linalg.norm(steps[:, legs], axis=2).sum(axis=1)
        sites = np.abs(np.array(path[1:]) - path[0])
        paths.append((sites, idx[:, legs].T, length))
    ell = np.repeat(np.arange(d.shape[-1]), 2 * np.arange(d.shape[-1]) + 1)
    read = slice(1, 4)
    returns = np.empty((len(x), len(PATHS), len(p)), complex)
    for i, u in enumerate(real_space._translation_blocks(vectors, p, d.shape[-1] - 1)):
        t = 0.5 * np.expm1(2j * d[i][:, ell])
        center = np.exp(2j * d[i, 0, 1]) / 3
        for j, (sites, legs, length) in enumerate(paths):
            z = u[legs[0], :, read]
            for site, leg in zip(sites[:-1], legs[1:-1], strict=True):
                z = u[leg] @ (t[site, :, None] * z)
            z = u[legs[-1], read, :] @ (t[sites[-1], :, None] * z)
            returns[:, j, i] = (
                center * np.trace(z, axis1=-2, axis2=-1) * np.exp(-length * decay[i])
            )
    if not np.isfinite(returns).all():
        raise ArithmeticError("nonfinite return")
    return returns


def error(a, b):
    change = float(np.max(abs(a - b)))
    if not change < 1e-9:
        raise ArithmeticError(f"path consistency gate {change}")
    return change


def _contributions(origin, fine, mult, longitudinal):
    old = origin.real * mult[:, None] * longitudinal
    new = fine.real * mult[:, None] * longitudinal
    # The direct backscatter does not sample the midpoint at all.
    new[0] = old[0]
    return old, new


def correction(temp, p, d, decay):
    """Return Δχ of all 60 bent paths at temp (K), to be added exactly once.

    Use p, d, decay from source(archive). Both wave numbers are in Å⁻¹.
    Phases [momentum, absorber/nearest/far, l] are real radians. The host
    must already include linear correlated path damping on these paths.
    """
    v, two = thermal(temp)
    nodes, weights = roots_laguerre(16)
    z = waves(np.r_[0.0, np.sqrt(2 * v * nodes)], p, d, decay)
    fine = np.einsum("i,ijk->jk", weights, z[1:])
    old, new = _contributions(z[0], fine, multiplicities(), np.exp(-2 * p**2 * two))
    return (new[1:] - old[1:]).sum(0)


def integrate(archive):
    for file in (BASE, FOCUS):
        if foil.sha256(file) != EXPECTED[file.name]:
            raise ValueError(f"input digest changed: {file.name}")
    p, d, decay = source(archive)
    probe = tuple(x[::30] for x in source(archive, 14))
    high0 = waves([0.0], *probe)[0]
    focus = json.loads(FOCUS.read_text())
    mult = multiplicities()
    args = (p, d, decay)
    x = np.array([0.0, 0.1])
    bare = waves(x, *args)
    # Proper orthogonal rotation not preserving any of the three axes.
    rot = np.array([[1, 2, 2], [2, 1, -2], [-2, 2, -1]]) / 3
    np.testing.assert_allclose(np.linalg.det(rot), 1.0)
    origin = bare[0]
    no_bend = waves(np.zeros(8), *args)
    checks = dict(
        rotation=error(bare, waves(x, *args, rotation=rot)),
        baseline=error(origin[3].real, focus["unbent_chi"]),
        zero=error(np.einsum("i,ijk->jk", roots_laguerre(8)[1], no_bend), origin),
    )
    details = {}
    data = []
    for temp in series.T:
        v, two = thermal(temp)
        x8, w8 = roots_laguerre(8)
        x16, w16 = roots_laguerre(16)
        z = waves(np.sqrt(2 * v * np.r_[x8, x16]), *args)
        coarse = np.einsum("i,ijk->jk", w8, z[:8])
        fine = np.einsum("i,ijk->jk", w16, z[8:])
        entry = dict(
            variance_A2=v,
            longitudinal_A2=two,
            quadrature=error(coarse, fine),
            reverse=error(z[:, [1, 4, 6]], z[:, [2, 5, 7]]),
            direct=error(z[:, 0], origin[0]),
        )
        if str(temp) in focus:
            entry["focus"] = error(fine[3].real, focus[str(temp)]["chi"])
        longitudinal = np.exp(-2 * p**2 * two)
        old, new = _contributions(origin, fine, mult, longitudinal)
        if temp in (11, 293):
            high = waves(np.sqrt(2 * v * x16), *probe)
            high_delta = (
                (np.einsum("i,ijk->jk", w16, high) - high0).real
                * mult[:, None]
                * longitudinal[::30]
            )
            change = high_delta - (new - old)[:, ::30]
            entry["angular_delta_max"] = [
                float(np.max(abs(change[1:stop].sum(axis=0)))) for stop in (4, 8)
            ]
            if not np.all(np.array(entry["angular_delta_max"]) < 1e-5):
                raise ArithmeticError("angular check failed")
        details[str(temp)] = entry
        data.append([old, new])
        print(temp, entry, flush=True)
    return np.array(data), dict(
        counts=dict(zip(NAMES, mult.tolist(), strict=True)),
        checks=checks,
        temperatures=details,
    )


def baseline():
    table = np.loadtxt(BASE, delimiter=",", skiprows=1).reshape(
        len(series.T), len(K), 5
    )
    np.testing.assert_array_equal(
        table[:, :, 0], np.broadcast_to(series.T[:, None], table.shape[:2])
    )
    np.testing.assert_array_equal(table[:, :, 1], np.broadcast_to(K, table.shape[:2]))
    return table[:, :, 2], table[:, :, 4]


def aps_targets():
    energy, mu, header = aps.transmission(
        aps._verified(aps.HYPER_XAS / aps.XDI, aps.XDI)
    )
    mod = ModuleType("xasnorm")
    exec(
        compile(
            aps._verified(aps.HYPER_XAS / aps.REDUCER, aps.REDUCER), aps.REDUCER, "exec"
        ),
        mod.__dict__,
    )
    return {
        label: aps.reduce_scan(mod, energy, mu, edge)
        for label, edge in [
            ("aps_derivative", mod.find_e0(energy, mu)),
            ("aps_header", header),
        ]
    }


def groups(delta):
    return np.stack([delta[1:3].sum(0), delta[3], delta[4:6].sum(0), delta[6:].sum(0)])


def compare(base, feff, delta, target):
    """Decompose the change in squared residual with the final signed cross terms."""
    changes = groups(delta) * K**2
    spectra = {"baseline": base * K**2, "feff": feff * K**2}
    for model, n in (("end", 2), ("all", 4)):
        spectra[model] = spectra["baseline"] + changes[:n].sum(0)
    result = {}
    for window, start in (("full", 3), ("high", 7)):
        keep = start <= K
        y = target[keep]
        rows = {}
        for name, z in spectra.items():
            a = z[keep]
            rows[name] = dict(
                r=np.corrcoef(y, a)[0, 1],
                R=np.sum((a - y) ** 2) / (y @ y),
                A=np.linalg.norm(a) / np.linalg.norm(y),
            )
            if name in ("end", "all"):
                n = 2 if name == "end" else 4
                terms = (
                    changes[:n, keep]
                    @ (a + spectra["baseline"][keep] - 2 * y)
                    / (y @ y)
                )
                np.testing.assert_allclose(
                    terms.sum(),
                    rows[name]["R"] - rows["baseline"]["R"],
                    atol=1e-13,
                    rtol=0,
                )
                rows[name]["delta_R_terms"] = terms.tolist()
        result[window] = rows
    return result


def gates(results, model):
    def better(s):
        b, a = s["high"]["baseline"], s["high"][model]
        return bool(
            abs(a["A"] - 1) < abs(b["A"] - 1)
            and a["R"] < b["R"]
            and s["full"][model]["R"] <= s["full"]["baseline"]["R"]
        )

    pass_cases = {k: better(results[k]) for k in ("11", "293", "aps_derivative")}
    cooling = results["cooling"]["full"]
    pass_cases["cooling"] = bool(cooling[model]["R"] < cooling["baseline"]["R"])
    return dict(criteria=pass_cases, passed=all(pass_cases.values()))


def run(archive, output):
    output.mkdir(parents=True, exist_ok=False)
    values, info = integrate(archive)
    delta = values[:, 1] - values[:, 0]
    base, feff = baseline()
    y = series.targets(foil.ARCHIVE)
    results = {
        str(t): compare(*args)
        for t, *args in zip(series.T, base, feff, delta, y, strict=True)
    }
    results["cooling"] = compare(*(x[0] - x[-1] for x in (base, feff, delta, y)))
    scans = aps_targets()
    for key, (target, _) in scans.items():
        results[key] = compare(base[-1], feff[-1], delta[-1], target)
    table = output / "prediction.csv"
    labels = ["T_K", "k_Ainv", "base", "end", "all"] + [
        f"{m}_{key}" for m in ("straight", "bent") for key in NAMES
    ]
    rows = []
    for t, b, v, z in zip(series.T, base, values, delta, strict=True):
        rows.append(
            np.column_stack(
                [
                    np.full_like(K, t),
                    K,
                    b,
                    b + z[1:4].sum(0),
                    b + z[1:].sum(0),
                    v.reshape(-1, len(K)).T,
                ]
            )
        )
    np.savetxt(
        table,
        np.vstack(rows),
        fmt="%.17g",
        delimiter=",",
        header=",".join(labels),
        comments="",
    )
    files = [
        Path(__file__),
        Path(debye.__file__),
        Path(series.__file__),
        Path(aps.__file__),
        Path(foil.__file__),
        table,
    ]
    info.update(
        R_A=R,
        diameter_A=DIAMETER,
        sha256=EXPECTED | {p.name: foil.sha256(p) for p in files},
        translation_sha256=hashlib.sha256(
            inspect.getsource(real_space._translation_blocks).encode()
        ).hexdigest(),
        member_sha256=series.DIGESTS,
        aps_sha256={n: aps.SHA256[n] for n in (aps.XDI, aps.REDUCER)},
        scans={k: v[1] for k, v in scans.items()},
        scores=results,
        gates={m: gates(results, m) for m in ("end", "all")},
    )
    (output / "report.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )
    print(info["gates"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--archive", type=Path, default=ARCHIVE)
    args = cli.parse_args()
    run(args.archive, args.output)
