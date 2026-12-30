"""A frozen Cu K diagnostic with two-shell neutron force constants.

The phonon covariance is a tensor on the fcc lattice. Only the complete
8 Å half-path window is changed. Longer returns keep their original
per-leg correlated Debye factors. No experimental information enters
the phonon calculation or the path replacement.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.special import i0e, roots_laguerre

from atomx.constants import units
from atomx.scattering import closed_paths, debye, real_space
from scripts import cu_k_bending as bend
from scripts import cu_k_temperature as series
from scripts import tier2_cu_predict as cu
from scripts import tier2_cu_report as report

TEMPS = tuple(map(int, series.T))
D = cu.TF_COMPACT.parent
BASE = D / "tf32.csv"
BASE_SHA = "04b970f704f99656f1aa4d50246c46c33280f508941322a5b4d1cc483cf04ff3"
# Vila et al., arXiv:cond-mat/0702397 Table I, Cu 49 K neutron column.
# Pair stiffnesses in N/m: 110 xx, zz, xy, 200 xx, yy.
BVK = (13.278, -1.351, 14.629, -0.041, -0.198)
MASS = 63.546 * units._amu
HALF = 3.615 / 2


def bonds():
    """All eighteen oriented neighbours, in units of half the cubic cell."""
    a, c, b, d, e = BVK
    for t in itertools.product(range(-2, 3), repeat=3):
        v = np.array(t)
        length2 = v @ v
        if length2 == 2:
            pair = b * np.outer(v, v) + np.diag(np.where(v, a - b, c))
        elif length2 == 4:
            pair = np.diag(np.where(v, d, e))
        else:
            continue
        yield v, pair


def primitive(v):
    """Components along the primitive 011, 101, 110 lattice vectors."""
    v = np.asarray(v)
    if v.dtype.kind != "i" or v.shape[-1:] != (3,) or np.any(v.sum(-1) % 2):
        raise ValueError("expected integer fcc translations")
    return v.sum(-1, keepdims=True) // 2 - v


def covariance(n, separations, temps=TEMPS, *, bonds_fn=bonds):
    """Pair-displacement tensor in Å² for each T and integer fcc separation."""
    if not isinstance(n, int) or not 3 <= n <= 80 or not len(temps):
        raise ValueError("expected mesh 3..80 and nonempty temperatures")
    r = primitive(separations)
    k = np.zeros((n, n, n, 3, 3))
    for v, pair in bonds_fn():
        k[0, 0, 0] += pair
        k[tuple(primitive(v) % n)] -= pair
    dyn = np.fft.fftn(k, axes=(0, 1, 2))
    if abs(dyn.imag).max() > 1e-12 or abs(dyn[0, 0, 0]).max() > 1e-12:
        raise ArithmeticError("loss of inversion or acoustic sum rule")
    vals, e = np.linalg.eigh(dyn.real.reshape(-1, 3, 3))
    del k, dyn
    if vals[1:].min() <= 0:
        raise ArithmeticError("unstable lattice")
    w = np.sqrt(vals[1:] / MASS)
    tensors = []
    for t in temps:
        if not np.isfinite(t) or t < 0:
            raise ValueError("expected finite nonnegative temperatures")
        weight = (1e20 * units._hbar / MASS) / w
        if t:
            weight /= np.tanh(units._hbar * w / (2 * units._k * t))
        # The translational zero mode cancels in every pair difference.
        # The weight includes the factor two in 2(C_0 - C_R).
        modes = np.zeros((n**3, 3, 3))
        modes[1:] = (e[1:] * weight[:, None]) @ e[1:].swapaxes(-2, -1)
        table = np.fft.ifftn(modes.reshape(n, n, n, 3, 3), axes=(0, 1, 2))
        if abs(table.imag).max() > 1e-11:
            raise ArithmeticError("non-real displacement covariance")
        delta = table[0, 0, 0].real - table.real[tuple(np.moveaxis(r % n, -1, 0))]
        tensors.append(delta)
        del modes, table
    return np.stack(tensors), [
        float(x / (2 * np.pi * 1e12)) for x in (w.min(), w.max())
    ]


def axes():
    """Longitudinal and transverse directions at 110."""
    return np.array([[1, 1, 0], [1, -1, 0], [0, 0, 1]]) / np.sqrt([[2], [2], [1]])


def condition(d1, d2):
    """Middle displacement conditioned on zero end-to-end displacement."""
    u = axes()
    var = u @ (d1 - d2 / 4) @ u.T
    if abs(var - np.diag(var.diagonal())).max() > 1e-11 or var.diagonal().min() <= 0:
        raise ArithmeticError("invalid conditional 110 covariance")
    return var.diagonal()[1:], u[0] @ d2 @ u[0]


def bending(pair, source, order):
    v, two = condition(*pair)
    p, d, decay = source
    x, w = roots_laguerre(order)
    # x = radius² / (2 max(v)). i0e removes the largest exponential,
    # so the remaining weight function is exp(-x) for either anisotropy.
    scale = max(v)
    w *= scale / np.sqrt(v.prod()) * i0e(0.5 * x * scale * np.ptp(1 / v))
    if abs(w.sum() - 1) > 1e-10:
        raise ArithmeticError("radial probability is unconverged")
    z = bend.waves(np.r_[0.0, np.sqrt(2 * scale * x)], p, d, decay)
    avg = np.einsum("i,ijk->jk", w, z[1:])
    old, new = bend._contributions(
        z[0], avg, bend.multiplicities(), np.exp(-2 * p**2 * two)
    )
    return (new - old).sum(0)


def orbits(x):
    """Group ordered walks by cubic operations, not by distances alone.

    Each prefix has at most 48 copies. Generate all one-step extensions
    of one representative, canonicalize under Oh and retain multiplicity.
    """
    lookup = {tuple(v): j for j, v in enumerate(x)}
    maps = np.array(
        [
            [lookup[tuple(v)] for v in x[:, perm] * signs]
            for perm in itertools.permutations(range(3))
            for signs in itertools.product((-1, 1), repeat=3)
        ]
    )
    lengths = HALF * np.linalg.norm(x[:, None] - x[None], axis=-1)
    paths = np.array([[0]])
    counts = np.ones(1, dtype=int)
    for n in range(2, 7):
        walked = lengths[paths[:, :-1], paths[:, 1:]].sum(1)
        leg = lengths[paths[:, -1]]
        i, j = np.nonzero((leg > 0) & (walked[:, None] + leg + lengths[0] <= 16))
        ext = np.column_stack((paths[i], j))
        # Numeric lexicographic key with six base-177 digits fits int64.
        key = np.zeros((len(maps), len(ext)), dtype=np.int64)
        for column in ext.T:
            key *= len(x)
            key += maps[:, column]
        _, first, ids = np.unique(key.min(0), return_index=True, return_inverse=True)
        paths = ext[first]
        mult = np.zeros(len(paths), dtype=int)
        np.add.at(mult, ids.ravel(), counts[i])
        counts = mult
        keep = paths[:, -1] != 0
        if counts[keep].sum() != cu.COUNT[n - 2] or counts.max() > 48:
            raise ArithmeticError("invalid path multiplicity")
        yield paths[keep], counts[keep]


def variance(points, tensor):
    """Linear half-length variance given all relative covariance matrices."""
    step = np.roll(points, -1, axis=1) - points
    unit = step / np.linalg.norm(step, axis=-1, keepdims=True)
    g = (np.roll(unit, 1, axis=1) - unit) / 2
    var = -0.5 * np.einsum("pia,pijab,pjb->p", g, tensor, g)
    if not np.isfinite(var).all() or np.any(var <= 0):
        raise ArithmeticError("nonphysical half-length covariance")
    return var


def paths(electronic, x, tensors):
    xyz, p, phases, decay = electronic
    orbs = list(orbits(x))
    sizes = [len(v) for v, _ in orbs]
    if sum(sizes) > 8192:
        raise ValueError("exceeded frozen Cu batch")
    _, reps, kind = np.unique(
        phases.swapaxes(0, 1), axis=0, return_index=True, return_inverse=True
    )
    amp = closed_paths._amplitudes(
        xyz,
        [v for paths_, _ in orbs for v in paths_],
        kind.ravel(),
        p,
        phases[:, reps],
        phases[:, 0, 1],
    )
    distance = np.linalg.norm(x[:, None] - x[None], axis=-1) * HALF
    deb = [debye.correlated_debye_msrd(distance, temperature_K=t) for t in TEMPS]
    exact = np.zeros((2, len(TEMPS), 5, len(p)))
    leg = np.zeros_like(exact)
    unit = x[:, None] - x[None]
    unit = unit / np.maximum(np.linalg.norm(unit, axis=-1, keepdims=True), 1)
    msrd_lattice = np.einsum("ija,tijab,ijb->tij", unit, tensors[0], unit)
    for row, ((v, mult), a) in enumerate(
        zip(orbs, np.split(amp, np.cumsum(sizes)[:-1]), strict=True)
    ):
        pts = xyz[v]
        lengths, weights = debye._path_weights(pts)
        base = a * mult[:, None] * np.exp(-lengths.sum(1)[:, None] * decay)
        ia, ib = v[:, :, None], v[:, None, :]
        for j, pair in enumerate(deb):
            raw = pair[ia, ib]
            msrd = (raw * weights).sum((1, 2))
            np.testing.assert_allclose(
                variance(pts, raw[..., None, None] * np.eye(3)),
                msrd,
                rtol=0,
                atol=1e-12,
            )
            rate = pair[v, np.roll(v, -1, axis=1)].sum(1)
            leg[0, j, row] = (base * np.exp(-rate[:, None] * p**2)).sum(0)
            lattice_rate = msrd_lattice[j, v, np.roll(v, -1, axis=1)].sum(1)
            leg[1, j, row] = (base * np.exp(-lattice_rate[:, None] * p**2)).sum(0)
            for model, var in enumerate(
                [msrd] + [variance(pts, tensor[j, ia, ib]) for tensor in tensors]
            ):
                exact[model, j, row] = (base * np.exp(-2 * var[:, None] * p**2)).sum(0)
    return exact, leg, sizes


def shell_table(x, tensor):
    rows = []
    for v in sorted(
        {tuple(sorted(abs(v), reverse=True)) for v in x[1:]},
        key=lambda a: (sum(t * t for t in a), a),
    ):
        ix = np.where((x == v).all(1))[0][0]
        r = HALF * np.linalg.norm(v)
        u = v / np.linalg.norm(v)
        for j, t in enumerate(TEMPS):
            m = tensor[j, 0, ix]
            para = u @ m @ u
            rows.append(
                [
                    *v,
                    t,
                    r,
                    debye.correlated_debye_msrd(r, temperature_K=t),
                    para,
                    np.trace(m) - para,
                ]
            )
    return np.array(rows)


def evaluate(*, bonds_fn, mesh):
    """Apply one lattice model to the same frozen 8 Å electronic returns."""
    if cu.foil.sha256(BASE) != BASE_SHA:
        raise ValueError("TF reference changed")
    ref = np.loadtxt(BASE, delimiter=",", skiprows=1).reshape(10, 61, 8)
    np.testing.assert_array_equal(
        ref[:, :, 0], np.broadcast_to(np.array(TEMPS)[:, None], (len(TEMPS), 61))
    )
    np.testing.assert_array_equal(
        ref[:, :, 1], np.broadcast_to(cu.GRID, (len(TEMPS), 61))
    )
    electronic, source = cu.inputs(cu.TF_COMPACT)
    xyz = electronic[0]
    x = np.rint(xyz / HALF).astype(int)
    np.testing.assert_allclose(x * HALF, xyz, rtol=0, atol=1e-12)
    pairs = x[:, None] - x[None]
    tensor, freq = covariance(mesh, pairs, bonds_fn=bonds_fn)
    checks = {}
    exact, leg, sizes = paths(electronic, x, [tensor])
    baseline = ref[:, :, 6]
    checks.update(
        single=bend.error(exact[0, :, 0], ref[:, :, 2]),
        reference=bend.error(ref[:, :, 3] + (exact[0] - leg[0]).sum(1), ref[:, :, 4]),
        combined=bend.error(ref[:, :, 4] + ref[:, :, 5], baseline),
    )
    print(sizes, checks, flush=True)
    controls = ref[:, :, 5]
    ii = [np.where((x == [i, i, 0]).all(1))[0][0] for i in [1, 2]]
    dense = np.stack([bending(z[0, ii], source, 32) for z in tensor])
    replacement = baseline + (exact[1] - exact[0]).sum(1) + dense - controls
    checks["single_leg"] = bend.error(exact[:, :, 0], leg[:, :, 0])
    curves = dict(
        debye=baseline,
        single_only=baseline + exact[1, :, 0] - exact[0, :, 0],
        lattice=replacement,
    )
    data = np.stack(
        [
            ref[:, :, 0],
            ref[:, :, 1],
            *curves.values(),
            *np.moveaxis(exact[1] - exact[0], 1, 0),
            dense - controls,
            (leg[1] - leg[0]).sum(1),
        ],
        axis=-1,
    )
    return (
        curves,
        data,
        shell_table(x, tensor),
        dict(
            checks=checks,
            orbits=sizes,
            counts=cu.COUNT,
            frequency_THz=freq,
        ),
        tensor,
    )


def changes():
    curves, data, shells, details, _ = evaluate(bonds_fn=bonds, mesh=80)
    details["force_constants_N_per_m"] = BVK
    details["checks"]["endpoint"] = bend.error(
        curves["lattice"][[0, -1]], endpoints()[:, :, 4]
    )
    return curves, data, shells, details


ENDPOINT = D.parent / "lattice/prediction.csv"


def endpoints():
    if (
        cu.foil.sha256(ENDPOINT)
        != "bfead92277e4fa06c5800b013a7ef1fdcd10aea004e7516f8d03793dceab8bc6"
    ):
        raise ValueError("endpoint identity")
    return np.loadtxt(ENDPOINT, delimiter=",", skiprows=1).reshape(2, 61, 11)


def scores(curves):
    target = series.targets(cu.foil.ARCHIVE)
    if cu.foil.sha256(bend.BASE) != bend.EXPECTED[bend.BASE.name]:
        raise ValueError("FEFF archive changed")
    feff = np.loadtxt(bend.BASE, delimiter=",", skiprows=1).reshape(10, 61, 5)[:, :, 4]
    all_models = dict(**curves, feff=feff)
    cases = {}
    for j, t in enumerate(TEMPS):
        cases[str(t)] = {
            k: report.scores(z[j], target[j]) for k, z in all_models.items()
        }
    cases["cooling"] = {
        k: report.scores(z[0] - z[-1], target[0] - target[-1])
        for k, z in all_models.items()
    }
    aps = report.aps_check(
        dict(
            atomx=curves["lattice"][-1],
            **{k: v[-1] for k, v in all_models.items() if k != "lattice"},
        )
    )
    for case in aps.values():
        case["lattice"] = case.pop("atomx")
    criteria = {}
    for name, case in cases.items():
        a, b = case["debye"], case["lattice"]
        criteria[name] = {key: b[key] <= a[key] for key in ["R", "high_R"]}
        if name != "cooling":
            criteria[name]["amplitude"] = abs(b["high_amplitude"] - 1) < abs(
                a["high_amplitude"] - 1
            )
    return dict(
        scores={**cases, **aps},
        criteria=criteria,
        passed=all(all(g.values()) for g in criteria.values()),
    )


def inputs():
    files = [
        Path(__file__),
        cu.TF_COMPACT,
        BASE,
        bend.BASE,
        ENDPOINT,
        *[
            Path(m.__file__)
            for m in [
                debye,
                closed_paths,
                real_space,
                cu,
                cu.shells,
                bend,
                report,
                series,
                cu.foil,
                report.aps,
            ]
        ],
    ]
    return {p.name: cu.foil.sha256(p) for p in files}


def run(dest):
    if dest.resolve() == ENDPOINT.parent.resolve():
        raise ValueError("use fresh folder, preserve frozen endpoints")
    sha = inputs()
    curves, data, shells, details = changes()
    details.update(scores(curves))
    if sha != inputs():
        raise ValueError("source changed during evaluation")
    write_result(dest, sha, data, shells, details)


def write_result(dest, sha, data, shells, details):
    details.update(
        inputs=sha,
        foil_members=series.DIGESTS,
        aps_inputs={
            f: report.aps.SHA256[f] for f in [report.aps.XDI, report.aps.REDUCER]
        },
    )
    dest.mkdir(exist_ok=True, parents=True)
    np.savetxt(
        dest / "shells.csv",
        shells,
        delimiter=",",
        comments="",
        header="h,k,l,T_K,r_A,debye_A2,longitudinal_A2,sum_transverse_A2",
    )
    np.savetxt(
        dest / "prediction.csv",
        data.reshape(-1, 12),
        delimiter=",",
        comments="",
        header="T_K,k_Ainv,debye,single_only,lattice,d2,d3,d4,d5,d6,d_bend,leg_delta",
    )
    details["outputs"] = {
        k: cu.foil.sha256(dest / k) for k in ("shells.csv", "prediction.csv")
    }
    (dest / "report.json").write_text(
        json.dumps(details, indent=2, allow_nan=False) + "\n"
    )
    print(details["checks"], details["criteria"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    run(p.parse_args().output)
