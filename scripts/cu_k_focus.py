"""Conditional Cu K bending for every three-site collinear return through 8 Å."""

import argparse
import hashlib
import inspect
import itertools
import json
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import roots_laguerre

from atomx.scattering import closed_paths, debye, real_space
from scripts import cu_k_bending as bend
from scripts import tier2_cu_predict as predict
from scripts import tier2_cu_shells as shells

K = bend.K
R = bend.R
BASE_60 = bend.DOCS / "spectra_tier2/bending/prediction.csv"
HASH_60 = "18073380a418dda0854aa17389845e9e89b1597493d716f8325a15b3721ffa3b"
GROUPS = ("short", "revisit", "axis", "unequal")
PAIRS = tuple(itertools.permutations(range(3), 2))


@dataclass(frozen=True)
class Route:
    path: tuple[int, ...]
    count: int
    group: str


@dataclass(frozen=True)
class Line:
    """Positions on a line in Å. Variables b and c are adjacent spacings."""

    b: float
    c: float
    routes: tuple[Route, ...]

    @property
    def z(self):
        return np.array([0.0, self.b, self.b + self.c])

    def positions(self, bends):
        x = np.asarray(bends)
        pts = np.zeros((len(x), 3, 3))
        pts[:, :, 2] = self.z
        pts[:, 1, 0] = x
        return pts

    def kinds(self):
        separation = np.abs(self.z[:, None] - self.z)
        return np.where(separation == 0, 0, np.where(np.isclose(separation, R), 1, 2))


@lru_cache(maxsize=1)
def lines():
    """Generate all three-site returns on the only possible fcc spacings.

    A span of at most 8 Å is either two or three nearest-neighbor intervals
    or two second-neighbor intervals. Equal spacing has two source classes.
    Unequal spacing distinguishes the two ends even after reflection.
    """
    rows = []
    for b, c, axes, label in [
        (R, R, 6, "short"),
        (3.615, 3.615, 3, "axis"),
        (R, 2 * R, 6, "unequal"),
    ]:
        z = np.array([0.0, b, b + c])
        counts = (2 * axes, axes) if b == c else (2 * axes,) * 3
        routes = []
        for start, count in enumerate(counts):
            for n in range(3, 7):
                for interior in itertools.product(range(3), repeat=n - 1):
                    path = (start, *interior)
                    if len(set(path)) != 3:
                        continue
                    lengths = abs(np.diff(z[[*path, start]]))
                    if lengths.min() == 0 or lengths.sum() > 16:
                        continue
                    # For an equal nearest-neighbor line, repeating either
                    # outer site increases the perimeter from 4R to 6R.
                    repeat = path.count(0) > 1 or path.count(2) > 1
                    group = "revisit" if label == "short" and repeat else label
                    routes.append(Route(path, count, group))
        rows.append(Line(b, c, tuple(routes)))
    return tuple(rows)


def audit_counts():
    """Cross-check the direct generators against the full fcc path catalog."""
    x, s = shells.sites(8)
    index = np.rint(x / 1.8075).astype(int)
    np.testing.assert_allclose(index * 1.8075, x, rtol=0, atol=1e-13)
    kind = np.where(s == 0, 0, np.where(s == 2, 1, 2))
    target = Counter()

    def signature(pts, types):
        i, j = np.triu_indices(len(pts), 1)
        # Integer squared distances in half-cell units, with full route order.
        squares = np.sum((pts[i] - pts[j]) ** 2, axis=-1) / 1.8075**2
        np.testing.assert_allclose(squares, np.rint(squares), atol=1e-12, rtol=0)
        return tuple(types), tuple(np.rint(squares).astype(int))

    for path, m in closed_paths._classes(x, kind, 16.0, 6):
        distinct = np.unique(path)
        if len(distinct) == 3 and not np.cross(*index[distinct[1:]]).any():
            target[signature(x[path], kind[path])] += int(m)
    derived = Counter()
    counts = {g: [0] * 4 for g in GROUPS}
    for line in lines():
        for route in line.routes:
            path = list(route.path)
            derived[
                signature(line.positions([0])[0, path], line.kinds()[path[0], path])
            ] += route.count
            counts[route.group][len(path) - 3] += route.count
    if target != derived or sum(target.values()) != 450:
        raise ArithmeticError("collinear paths, phase classes or multiplicities differ")
    return dict(signatures=len(target), directed_by_order_3_to_6=counts)


def thermal(line, temp):
    """Conditional transverse variance and linear longitudinal half-length variance."""
    left, right, span = debye.correlated_debye_msrd(
        [line.b, line.c, line.b + line.c], temperature_K=temp
    )
    cross = (left + span - right) / 2
    var = left - cross**2 / span
    reflected = right - (span - cross) ** 2 / span
    if not (var > 0 and abs(var - reflected) < 1e-12):
        raise ArithmeticError("invalid conditional covariance")
    # The inner and far displacements relative to the left endpoint have
    # covariance cross. Count all traversals of each interval.
    # A full return traverses each interval an even number of times.
    longitudinal = []
    for route in line.routes:
        path = np.array(route.path)
        towards = np.roll(path, -1)
        n = np.count_nonzero((path == 0) & (towards != 0))
        m = np.count_nonzero((path == 2) & (towards != 2))
        # d(half length) = (n-m) dU + m dV, also for direct 0<->2 legs.
        longitudinal.append(
            (n - m) ** 2 * left + m * m * span + 2 * m * (n - m) * cross
        )
    return var, np.array(longitudinal)


def _waves(line, bends, p, d, decay, rotation=None):
    """Complex ordered waves [bend, route, momentum] before longitudinal disorder."""
    points = line.positions(bends)
    if rotation is not None:
        points = points @ rotation
    vectors = []
    blocks = {}
    lengths = {}
    for i, j in PAIRS:
        step = points[:, j] - points[:, i]
        lengths[i, j] = np.linalg.norm(step, axis=-1)
        if not (lengths[i, j] >= bend.DIAMETER).all():
            raise ValueError("overlapping Cu path spheres")
        if 1 not in (i, j):
            step = step[:1]
        blocks[i, j] = slice(len(vectors), len(vectors) + len(step))
        vectors.extend(step)
    vectors = np.array(vectors)
    count = len(bends)
    ell = np.repeat(np.arange(d.shape[2]), 2 * np.arange(d.shape[2]) + 1)
    kind = line.kinds()
    routes = []
    for route in line.routes:
        path = route.path
        length = sum(lengths[q] for q in itertools.pairwise((*path, path[0])))
        routes.append((path, length))
    result = np.empty((count, len(routes), len(p)), complex)
    read = slice(1, 4)
    for k, u in enumerate(real_space._translation_blocks(vectors, p, d.shape[2] - 1)):
        phase = 0.5 * np.expm1(2j * d[k][:, ell])
        source = np.exp(2j * d[k, 0, 1]) / 3
        prefix = {}
        for j, (path, length) in enumerate(routes):
            start = path[0]
            for stop in range(2, len(path) + 1):
                key = path[:stop]
                if key in prefix:
                    continue
                a, b = key[-2:]
                block = u[blocks[a, b]]
                z = block[:, :, read] if stop == 2 else block @ prefix[key[:-1]]
                prefix[key] = phase[kind[start, b], :, None] * z
            z = u[blocks[path[-1], start], read, :] @ prefix[path]
            result[:, j, k] = (
                source * np.trace(z, axis1=-2, axis2=-1) * np.exp(-decay[k] * length)
            )
    if not np.isfinite(result).all():
        raise ArithmeticError("nonfinite return")
    return result


def _angles(line, p, d, decay):
    args = (p[::30], d[::30], decay[::30])
    rot = np.array([[1, 2, 2], [2, 1, -2], [-2, 2, -1]]) / 3
    x = [0.0, 0.1]
    straight = _waves(line, x, *args)
    return bend.error(straight, _waves(line, x, *args, rotation=rot))


def _increments(temp, p, d, decay, *, verify=False):
    """Corrections grouped for diagnostics, always evaluated together."""
    n, w = roots_laguerre(16)
    n8, w8 = roots_laguerre(8)
    result = np.zeros((len(GROUPS), len(p)))
    audit = []
    for line in lines():
        var, longitudinal = thermal(line, temp)
        x = np.r_[0, n, n8] if verify else np.r_[0, n]
        z = _waves(line, np.sqrt(2 * var * x), p, d, decay)
        fine = np.einsum("i,ijk->jk", w, z[1:17])
        if verify:
            paths = [q.path for q in line.routes]
            rev = [paths.index((path[0], *path[:0:-1])) for path in paths]
            coarse = np.einsum("i,ijk->jk", w8, z[17:])
            points = line.positions([0.0])[0]
            ref = np.array(
                [
                    debye.correlated_debye_path_msrd(
                        points[list(path)], temperature_K=temp
                    )
                    for path in paths
                ]
            )
            np.testing.assert_allclose(longitudinal, ref, atol=1e-12, rtol=0)
            audit.append(
                dict(
                    intervals_A=[line.b, line.c],
                    variance_A2=var,
                    longitudinal_max_error=float(max(abs(longitudinal - ref))),
                    reverse=bend.error(z, z[:, rev]),
                    quadrature=bend.error(fine, coarse),
                )
            )
        delta = (fine - z[0]).real * np.exp(-2 * p**2 * longitudinal[:, None])
        for q, row in zip(line.routes, delta, strict=True):
            result[GROUPS.index(q.group)] += row * q.count
    return result, audit


def correction(temp, p, d, decay):
    """Δχ on all 450 collinear three-site paths for the Cu 8 Å host.

    Arguments are T in K, p and decay in inverse Å and real phases
    d[momentum, absorber/nearest/bulk, l] in radians, as for cu_k_bending.
    Add this once to the original host with linear path Debye damping.
    It already includes the old 60 returns. Never add both corrections.
    """
    p, d, decay = map(np.asarray, (p, d, decay))
    if (
        p.ndim != 1
        or not len(p)
        or d.ndim != 3
        or d.shape[:2] != (len(p), 3)
        or not 2 <= d.shape[2] <= 15
        or decay.shape != p.shape
        or any(
            a.dtype.kind not in "iuf" or not np.isfinite(a).all() for a in (p, d, decay)
        )
        or not np.all(p > 0)
        or np.any(decay < 0)
    ):
        raise ValueError("invalid Cu momentum, phase or damping tables")
    return _increments(
        temp,
        p.astype(float, copy=False),
        d.astype(float, copy=False),
        decay.astype(float, copy=False),
    )[0].sum(0)


def _straight_check(line, temp, probe):
    """Three-site inclusion-exclusion using the unchanged linear host."""
    p, d, decay = probe
    xyz = line.positions([0.0])[0]
    origin = _waves(line, [0.0], *probe)[0].real
    _, longitudinal = thermal(line, temp)
    want = np.zeros((4, len(p)))
    have = np.zeros_like(want)
    for j, route in enumerate(line.routes):
        have[len(route.path) - 3] += (
            origin[j] * route.count * np.exp(-2 * p**2 * longitudinal[j])
        )
    # The two-site subtractions cancel all returns not touching both other sites.
    for source in sorted({route.path[0] for route in line.routes}):
        (multiplicity,) = {r.count for r in line.routes if r.path[0] == source}
        a, b = sorted(set(range(3)) - {source})
        for ids, sign in (([source, a, b], 1), ([source, a], -1), ([source, b], -1)):
            exact = closed_paths.closed_paths(
                xyz[ids],
                p,
                d[:, line.kinds()[source, ids]],
                decay,
                half_length_A=8.0,
                max_legs=6,
                temperature_K=temp,
            )["exact"]
            want += sign * multiplicity * exact[1:]
    return bend.error(have, want)


def _zero_check(line, *probe):
    bare = _waves(line, [0.0], *probe)[0]
    nodes, weights = roots_laguerre(16)
    average = np.einsum(
        "i,ijk->jk", weights, _waves(line, np.zeros_like(nodes), *probe)
    )
    return bend.error(average, bare)


def _score(y, z):
    """Raw signed k²χ in a fixed window, no adjustment of y or z."""
    a = np.linalg.norm(z) / np.linalg.norm(y)
    c = y @ z / (np.linalg.norm(y) * np.linalg.norm(z))
    residual = np.sum((y - z) ** 2) / (y @ y)
    np.testing.assert_allclose(residual, 1 + a * a - 2 * a * c, rtol=0, atol=1e-13)
    return dict(A=a, c=c, R=residual, r=np.corrcoef(y, z)[0, 1])


def compare(base, feff, delta, target):
    """Keep the signed interference when attributing changes relative to 60 paths."""
    short = base + delta[0]
    new = short + delta[1:].sum(0)
    models = dict(linear=base, short=short, expanded=new, feff=feff)
    results = {}
    for label, lower in (("full", 3), ("high", 7)):
        take = lower <= K
        y = target[take]
        w = K[take] ** 2
        row = {name: _score(y, x[take] * w) for name, x in models.items()}
        b, a = row["short"], row["expanded"]
        parts = (delta[1:, take] * w) @ (w * (short + new)[take] - 2 * y) / (y @ y)
        dr = a["R"] - b["R"]
        norm = (a["A"] + b["A"] - a["c"] - b["c"]) * (a["A"] - b["A"])
        angle = -(a["A"] + b["A"]) * (a["c"] - b["c"])
        np.testing.assert_allclose([parts.sum(), norm + angle], dr, atol=1e-13, rtol=0)
        row.update(
            delta_R=dr,
            by_group=dict(zip(GROUPS[1:], parts, strict=True)),
            norm_term=norm,
            angle_term=angle,
        )
        results[label] = row
    return results


def acceptance(scores):
    checks = {}
    for name in ("11", "293", "aps_derivative"):
        row = scores[name]
        a, b = row["high"]["expanded"], row["high"]["short"]
        checks[name] = dict(
            high_A=bool(abs(a["A"] - 1) < abs(b["A"] - 1)),
            high_R=bool(a["R"] < b["R"]),
            full_R=bool(row["full"]["delta_R"] <= 0),
        )
    checks["cooling"] = {
        key: bool(value["delta_R"] < 0) for key, value in scores["cooling"].items()
    }
    return dict(passed=all(all(row.values()) for row in checks.values()), checks=checks)


def evaluate(base, feff, delta):
    targets = bend.series.targets(bend.foil.ARCHIVE)
    scores = {
        str(t): compare(b, f, q, y)
        for t, b, f, q, y in zip(bend.series.T, base, feff, delta, targets, strict=True)
    }
    scores["cooling"] = compare(*(x[0] - x[-1] for x in (base, feff, delta, targets)))
    scans = bend.aps_targets()
    for key, (target, _) in scans.items():
        scores[key] = compare(base[-1], feff[-1], delta[-1], target)
    return dict(
        scores=scores,
        acceptance=acceptance(scores),
        scans={k: v[1] for k, v in scans.items()},
    )


def angular_check(fine, reference, base, feff, scores):
    """Change only the two endpoint temperatures' bending corrections."""
    selected = [0, -1]
    finer = np.stack(fine)
    change = finer - reference[selected]
    errors = np.max(
        abs(np.stack([change.sum(1), change[:, 1:].sum(1)], axis=1)), axis=2
    )
    targets = bend.series.targets(bend.foil.ARCHIVE)[selected]
    cases = tuple((base[selected], feff[selected], finer, targets))
    rows = {key: compare(*(r[i] for r in cases)) for i, key in enumerate(("11", "293"))}
    rows["cooling"] = compare(*(r[0] - r[1] for r in cases))
    for key, (target, _) in bend.aps_targets().items():
        rows[key] = compare(base[-1], feff[-1], finer[-1], target)
    summary = {}
    for key, row in rows.items():
        for window, current in row.items():
            old = scores[key][window]["delta_R"]
            new = current["delta_R"]
            summary[f"{key}_{window}"] = dict(
                l12=old, l14=new, change=new - old, same_sign=bool(new * old > 0)
            )
    return dict(
        total_and_additional_max_abs_11_293=errors.tolist(),
        delta_R=summary,
        signs_stable=all(r["same_sign"] for r in summary.values()),
    )


def run(output, archive=bend.ARCHIVE):
    """Run all gates against the pinned Cu data. Failures in physics stay in the report."""
    for path, expected in [
        (BASE_60, HASH_60),
        (bend.BASE, bend.EXPECTED[bend.BASE.name]),
    ]:
        if bend.foil.sha256(path) != expected:
            raise ValueError(f"unexpected Cu baseline {path.name}")
    output.mkdir(parents=True, exist_ok=False)
    counts = audit_counts()
    print(counts, flush=True)
    args = predict.inputs(predict.COMPACT)[1]
    high = bend.source(archive, 14)
    probe = tuple(x[::30] for x in args)
    np.testing.assert_array_equal(high[1][:, :, :13], args[1])
    for i in (0, 2):
        np.testing.assert_array_equal(high[i], args[i])
    checks = dict(
        rotation=max(_angles(line, *args) for line in lines()),
        zero=max(_zero_check(line, *probe) for line in lines()),
        linear_host=max(
            _straight_check(line, t, probe) for line in lines() for t in (11, 293)
        ),
        temperatures={},
    )
    print(checks, flush=True)
    base, feff = bend.baseline()
    old = np.loadtxt(BASE_60, delimiter=",", skiprows=1).reshape(10, 61, -1)
    np.testing.assert_array_equal(base, old[:, :, 2])
    changes, fine_rows = [], []
    for temp, ref in zip(bend.series.T, old, strict=True):
        increment, details = _increments(temp, *args, verify=True)
        original = ref[:, 2] + increment[0]
        np.testing.assert_allclose(original, ref[:, 4], atol=1e-12, rtol=0)
        row = dict(
            old_max_error=float(max(abs(original - ref[:, 4]))), geometries=details
        )
        if temp in (11, 293):
            fine, _ = _increments(temp, *high)
            fine_rows.append(fine)
            diff = (fine - increment)[:, ::30]
            row["angular_max_error"] = [
                float(max(abs(diff[j:].sum(0)))) for j in (0, 1)
            ]
            if not max(row["angular_max_error"]) < 1e-5:
                raise ArithmeticError("angular refinement gate failed")
        changes.append(increment)
        checks["temperatures"][str(temp)] = row
        print(
            temp,
            "old max error",
            row["old_max_error"],
            "angular",
            row.get("angular_max_error"),
            flush=True,
        )
    delta = np.array(changes)
    table = output / "prediction.csv"
    rows = [
        np.column_stack(
            [np.full_like(K, t), K, b, b + inc[0], b + inc[0] + inc[1:].sum(0), inc.T]
        )
        for t, b, inc in zip(bend.series.T, base, delta, strict=True)
    ]
    np.savetxt(
        table,
        np.vstack(rows),
        delimiter=",",
        comments="",
        fmt="%.17g",
        header="T_K,k_inv_A,linear,short,expanded,"
        + ",".join(f"delta_{name}" for name in GROUPS),
    )
    result = evaluate(base, feff, delta)
    checks["angular_61"] = angular_check(fine_rows, delta, base, feff, result["scores"])
    files = [
        table,
        BASE_60,
        bend.BASE,
        predict.COMPACT,
        Path(archive),
        Path(__file__),
        *(
            Path(mod.__file__)
            for mod in (debye, bend, bend.series, bend.aps, bend.foil, predict, shells)
        ),
    ]
    result.update(
        checks=checks,
        counts=counts,
        sha256={
            str(p.relative_to(bend.DOCS))
            if p.is_relative_to(bend.DOCS)
            else p.name: bend.foil.sha256(p)
            for p in files
        },
        function_sha256={
            func.__name__: hashlib.sha256(inspect.getsource(func).encode()).hexdigest()
            for func in (
                real_space._translation_blocks,
                closed_paths._classes,
                closed_paths.closed_paths_temperatures,
            )
        },
        member_sha256=bend.series.DIGESTS,
        aps_sha256={k: bend.aps.SHA256[k] for k in (bend.aps.XDI, bend.aps.REDUCER)},
    )
    (output / "report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result["acceptance"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--archive", type=Path, default=bend.ARCHIVE)
    options = cli.parse_args()
    run(options.output, options.archive)
