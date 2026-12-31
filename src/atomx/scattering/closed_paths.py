"""Finite closed-path check of the factorized Cu Debye attenuation."""

from itertools import islice

import numpy as np

from atomx.scattering.debye import _path_weights, correlated_debye_msrd
from atomx.scattering.real_space import _translation_blocks, _wave_numbers


def _classes(xyz, types, cutoff, max_legs=4):
    """Ordered closed paths, grouped by the full distance matrix and site types.

    Partial paths may revisit the center. Discard a prefix only if even
    returning directly would exceed the perimeter cutoff.
    """
    d = np.linalg.norm(np.sort(abs(xyz[:, None] - xyz), axis=-1), axis=-1)
    paths = np.zeros((1, 1), dtype=int)
    lengths = np.zeros(1)
    batch = max(1, 1_000_000 // len(xyz))
    for n in range(2, max_legs + 1):
        # Tile the expansion, never truncate by amplitude. Store only
        # prefixes whose shortest return still satisfies the cutoff.
        ix, destinations = [], []
        count = 0
        for start in range(0, len(paths), batch):
            stop = start + batch
            leg = d[paths[start:stop, -1]]
            i, dest = np.nonzero(
                (leg > 0) & (lengths[start:stop, None] + leg + d[0] <= cutoff)
            )
            count += len(i)
            if count > 2_000_000:
                raise ValueError("closed path enumeration exceeds two million prefixes")
            ix.append(i + start)
            destinations.append(dest)
        if count == 0:
            break
        i = np.concatenate(ix)
        dest = np.concatenate(destinations)
        lengths = lengths[i] + d[paths[i, -1], dest]
        paths = np.column_stack((paths[i], dest))
        closed = paths[dest != 0]
        if not len(closed):
            continue
        a, b = np.triu_indices(n, 1)
        signatures = np.column_stack((types[closed], d[closed[:, a], closed[:, b]]))
        _, first, counts = np.unique(
            signatures, axis=0, return_index=True, return_counts=True
        )
        yield from zip(closed[first], counts, strict=True)


def closed_paths(
    positions_A,
    p_Ainv,
    phases,
    kappa_Ainv,
    *,
    half_length_A=5.5,
    temperature_K=293.0,
    max_legs=4,
):
    """Two- through max_legs (2–6, default 4) leg isotropic K-edge contributions on Cu sites.

    Positions in Å start with the absorber. p and kappa in inverse Å give
    real propagation momentum and amplitude decay per unit distance.
    Phases [momentum, site, l] are real, in radians. All sites use the
    same Cu displacement model even if their scattering phases differ.

    exact and leg are dimensionless chi arrays [leg count minus 2, p].
    exact uses the full covariance of linearized path length, leg uses
    independent per-leg damping calibrated to the two-leg return. Apply
    sum(exact - leg, axis=0) once to a leg-damped all-orders calculation.
    Longer paths then retain the per-leg approximation.
    """
    return closed_paths_temperatures(
        positions_A,
        p_Ainv,
        phases,
        kappa_Ainv,
        temperatures_K=[temperature_K],
        half_length_A=half_length_A,
        max_legs=max_legs,
    )[0]


def closed_paths_temperatures(
    positions_A,
    p_Ainv,
    phases,
    kappa_Ainv,
    *,
    temperatures_K,
    half_length_A=5.5,
    max_legs=4,
):
    """Evaluate :func:`closed_paths` for a vector of temperatures in kelvin.

    Return a list of independent results in input order. All temperatures
    share geometry, phases, momentum and loss. No electronic data survives
    the call. Changing any of these inputs (e.g. thermal expansion) requires
    a separate call. Leg-damped all-orders propagators are still T-dependent.
    Limits: four million site pairs, two million live prefixes, estimated
    output 512 MiB, translations 512 MiB per batch and 256 MiB for the
    half-path wave and amplitude buffers, plus at most 4 MiB for a group
    of half-path products. These are not process RSS limits.
    """
    xyz, d, decay = map(np.asarray, (positions_A, phases, kappa_Ainv))
    p = _wave_numbers(p_Ainv)
    temps = np.asarray(temperatures_K)
    if (
        not isinstance(max_legs, (int, np.integer))
        or not 2 <= max_legs <= 6
        or not all(
            a.dtype.kind in "iuf" and np.isfinite(a).all()
            for a in (xyz, d, decay, temps)
        )
        or xyz.ndim != 2
        or xyz.shape[1] != 3
        or not len(xyz)
        or len(np.unique(xyz, axis=0)) != len(xyz)
        or d.ndim != 3
        or d.shape[:2] != (len(p), len(xyz))
        or not 2 <= d.shape[2] <= 17
        or decay.shape not in ((), p.shape)
        or np.any(decay < 0)
        or not np.isfinite(half_length_A)
        or half_length_A <= 0
        or temps.ndim != 1
        or not temps.size
        or np.any(temps < 0)
    ):
        raise ValueError(
            "invalid Cu path geometry, angular channels, damping or temperature"
        )
    max_legs = int(max_legs)  # avoid narrow NumPy integer overflow in budget arithmetic
    xyz = xyz.astype(float)
    d = d.astype(float, copy=False)

    if len(xyz) ** 2 > 4_000_000:
        raise ValueError("path geometry exceeds four million pair distances")
    # Count the output buffers, copied counts and per-temperature Python
    # objects including array headers, even on very short momentum grids.
    per_temp = (len(p) + 1) * (max_legs - 1) * 16 + 1024
    if int(temps.size) * per_temp > 512 * 2**20:
        raise ValueError("path results exceed 512 MiB")
    _, reps, kind = np.unique(
        d.swapaxes(0, 1), axis=0, return_index=True, return_inverse=True
    )
    kind = kind.ravel()
    count = np.zeros(max_legs - 1, dtype=int)
    classes = np.zeros_like(count)
    spectra = np.zeros((len(temps), 2, len(count), len(p)))
    paths = _classes(xyz, kind, 2 * half_length_A, max_legs)
    # Bound complex wave storage and class-by-k amplitudes before allocating.
    # At most six half-path nodes per class, each with three p sources.
    n = d.shape[2] ** 2
    batch = min(8192, (256 * 2**20) // (max_legs * 3 * n * 16 + len(p) * 32))
    if not batch:
        raise ValueError("single path workspace exceeds 256 MiB")
    while records := list(islice(paths, batch)):
        vertices, multiplicities = zip(*records, strict=True)
        mult = np.asarray(multiplicities)
        order = np.array([len(v) - 2 for v in vertices])
        np.add.at(count, order, mult)
        np.add.at(classes, order, 1)
        amplitudes = _amplitudes(xyz, vertices, kind, p, d[:, reps], d[:, 0, 1])
        # Group by leg count, retaining identical sites on every revisit.
        for row in np.unique(order):
            take = np.flatnonzero(order == row)
            points = xyz[np.stack([vertices[i] for i in take])]
            lengths, weights = _path_weights(points)
            distances = np.linalg.norm(points[:, :, None] - points[:, None, :], axis=-1)
            base = (
                amplitudes[take]
                * mult[take, None]
                * np.exp(-lengths.sum(1)[:, None] * decay)
            )
            for j, temp in enumerate(temps):
                pair = correlated_debye_msrd(distances, temperature_K=temp)
                exact = 2 * np.sum(weights * pair, axis=(1, 2))
                idx = np.arange(points.shape[1])
                leg = pair[:, idx, np.roll(idx, -1)].sum(axis=1)
                for dest, rate in zip(spectra[j, :, row], (exact, leg), strict=True):
                    dest += (base * np.exp(-rate[:, None] * p**2)).sum(axis=0)
    if not np.isfinite(spectra).all():
        raise ArithmeticError("nonfinite Cu path amplitudes")
    return [
        dict(exact=exact, leg=leg, count=count.copy(), classes=classes.copy())
        for exact, leg in spectra
    ]


def _wave_groups(tree):
    """Topological batches sharing a directed leg, with three RHS per node."""
    depth = np.empty(len(tree), int)
    groups = {}
    for (parent, leg, site), child in tree.items():
        level = 0 if parent < 0 else depth[parent] + 1
        depth[child] = level
        groups.setdefault((level, leg), []).append((child, parent, site))
    # For lmax <= 16 one 64-node complex128 panel uses at most 867 KiB.
    for level, leg in sorted(groups):
        nodes = groups[level, leg]
        for start in range(0, len(nodes), 64):
            child, parent, site = np.array(nodes[start : start + 64]).T
            yield leg, child, parent if level else None, site


def _amplitudes(xyz, vertices, kind, p, phases, center):
    """Contract directed prefix/suffix trees with no amplitude screening."""
    n = phases.shape[2] ** 2
    vectors, forward, backward = {}, {}, {}
    left = np.empty(len(vertices), dtype=int)
    right = np.empty_like(left)
    for i, path in enumerate(vertices):
        steps = xyz[np.roll(path, -1)] - xyz[path]
        ids = [vectors.setdefault(tuple(v), len(vectors)) for v in steps]
        if len(vectors) * n * n * 16 > 512 * 2**20:
            raise ValueError("path translation blocks exceed 512 MiB")
        # The join site's t is on the incoming side exactly once. Repeated
        # visits to the absorber inside the path scatter like any other site.
        mid = (len(path) + 1) // 2
        prefix = suffix = -1
        for j in range(mid):
            key = (prefix, ids[j], kind[path[j + 1]])
            prefix = forward.setdefault(key, len(forward))
        for j in range(len(path) - 1, mid - 1, -1):
            key = (suffix, ids[j], kind[path[(j + 1) % len(path)]])
            suffix = backward.setdefault(key, len(backward))
        left[i], right[i] = prefix, suffix

    ell = np.repeat(np.arange(phases.shape[2]), 2 * np.arange(phases.shape[2]) + 1)
    incoming = np.empty((len(forward), n, 3), complex)
    outgoing = np.empty((len(backward), 3, n), complex)
    prefixes = list(_wave_groups(forward))
    suffixes = list(_wave_groups(backward))
    result = np.empty((len(vertices), len(p)))
    read = slice(1, 4)
    blocks = _translation_blocks(np.array(list(vectors)), p, phases.shape[2] - 1)
    for i in range(len(p)):
        u = next(blocks)
        t = 0.5 * np.expm1(2j * phases[i][:, ell])
        for leg, j, prev, site in prefixes:
            if prev is None:
                wave = u[leg, :, read]
            else:
                panel = incoming[prev].transpose(1, 0, 2).reshape(n, -1)
                wave = (u[leg] @ panel).reshape(n, -1, 3).transpose(1, 0, 2)
                del panel
            incoming[j] = t[site, :, None] * wave
            del wave
        for leg, j, prev, site in suffixes:
            if prev is None:
                outgoing[j] = u[leg, read, :]
            else:
                panel = outgoing[prev]
                panel *= t[site, None, :]
                outgoing[j] = (panel.reshape(-1, n) @ u[leg]).reshape(-1, 3, n)
                del panel
        phase = np.exp(2j * center[i])
        # The trace is bilinear, not a Hermitian inner product. Only after
        # the complex p-channel trace may we retain its real part for chi.
        for start in range(0, len(vertices), 128):
            sl = slice(start, start + 128)
            trace = np.einsum("pij,pji->p", outgoing[right[sl]], incoming[left[sl]])
            result[sl, i] = (phase * trace).real / 3
        del u
    return result
