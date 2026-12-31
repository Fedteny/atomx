"""Common first-order pair natural orbitals for no-pair 1s² and 1s np.

Select a shared radial subspace from five first-order Coulomb responses.
The response is a basis generator only. All energies and dipole amplitudes
come from fresh diagonalization, without an additive second-order energy.
"""

from dataclasses import dataclass

import numpy as np
from scipy import linalg as la

from atomx.methods import pair_dyson as pair
from atomx.methods import pair_relativistic as pr


def _ionic(f, potential):
    """Diagonalize the bare one-electron Hamiltonian inside each DHF positive block."""
    spin = {}
    energy = {}
    core = None
    ws = f.cache.bsp_data
    for k in dict.fromkeys(t[1] for t in f.keys):
        idx = [i for i, key in enumerate(f.keys) if key[1] == k]
        x = f.spinors[idx].reshape(len(idx), -1)
        h, s = pair.rpa.build_dirac_matrices(
            ws["ns"], k, f.nuclear_charge, ws, potential
        )
        if np.max(abs(x @ s @ x.T - np.eye(len(x)))) > 1e-8:
            raise ArithmeticError("DHF positive-space metric")
        m = x @ h @ x.T
        e, u = la.eigh((m + m.T) * 0.5)
        energy[k] = e
        spin[k] = (u.T @ x).reshape(len(x), 2, -1)
        if k == -1:
            core = u[0].copy()
    return spin, energy, core


def _column(f, spin, p, n):
    """Coulomb column from 1s np to every channel, in ordered radial coordinates.

    For 1s² use p=-1, n=0. In a J=0 same-κ channel the ordered radial
    tensor T is symmetric, T_ii=C_ii, T_ij=C_ij/sqrt(2) for i≠j.
    """
    j = int(p != -1)
    order = f.cache.bsp_data["ksp"]
    for a, b in pair._channels(list(spin), j):
        x = np.zeros((len(spin[a]), len(spin[b])))
        terms = [((-1, 0), (p, n), 1)]
        if j:
            terms.append(((p, n), (-1, 0), -((-1) ** (abs(p) - 1))))
        for (c, i), (d, m), sign in terms:
            for rank in range(2 * f.lmax + 1):
                factor = sign * pair._coefficient(a, b, c, d, j, rank)
                if not factor:
                    continue
                lhs = _products(spin[a], spin[c][i], order)
                rhs = _products(spin[b], spin[d][m], order)
                field = pair.gw._fields(rhs, f.cache.get_coulomb_factors(rank))
                x += factor * (lhs @ field.T)
        yield a, b, x


def _products(x, y, order):
    ids = np.column_stack((np.arange(len(x)), np.full(len(x), len(x))))
    return pair.gw._density(np.concatenate((x, y[None])), ids, order)


def _responses(f, spin, energy):
    """Remove the complete five-dimensional model space before taking denominators."""
    blocks = {k: [] for k in spin}
    for p, m in ((-1, 0), (1, 0), (-2, 0), (1, 1), (-2, 1)):
        target = energy[-1][0] + energy[p][m]
        for a, b, c in _column(f, spin, p, m):
            gap = energy[a][:, None] + energy[b][None, :] - target
            if a == -1:
                # Only 1s² or 1s np configurations can occur in this row.
                model = (0, slice(0, 1 if b == -1 else 2))
                c[model] = 0
                gap[model] = 1
            if gap.min() <= 0:
                raise ArithmeticError("unresolved external configurations")
            amp = -c / gap
            blocks[a].append(amp)
            blocks[b].append(amp.T)
    return blocks


def _basis(columns, fixed, n):
    """Orthogonalize the response columns to the immutable model orbitals."""
    size = columns[0].shape[0]
    if not len(fixed) < n <= size:
        raise ValueError("unavailable radial rank")
    q, r = la.qr(np.asarray(fixed).reshape(len(fixed), size).T)
    if len(fixed) and min(abs(r.diagonal())) < 1e-12:
        raise ArithmeticError("dependent radial references")
    locked, external = np.split(q, [len(fixed)], axis=1)
    panel = external.T @ np.concatenate(columns, axis=1)
    modes, values, _ = la.svd(panel, full_matrices=False)
    rank = n - len(fixed)
    if rank < len(values) and values[rank - 1] - values[rank] <= values[0] * 1e-12:
        raise ArithmeticError("degenerate boundary of natural orbitals")
    u = np.column_stack([locked, external @ modes[:, :rank]])
    if np.max(abs(u.T @ u - np.eye(n))) > 1e-10:
        raise ArithmeticError("contracted orthogonality")
    return u, values


def _contract(f, potential, n, *, residual_p=True):
    basis, energy, core = _ionic(f, potential)
    amplitudes = _responses(f, basis, energy)
    spin = {}
    h = {}
    tails = {}
    for k, s in basis.items():
        fixed = []
        if k == -1:
            fixed = [core, np.eye(len(s))[0]]
        elif k in (1, -2):
            fixed = np.eye(len(s))[:2]
            if residual_p:
                # The reference tail determines a subspace only. Do not change
                # the one-electron Hamiltonian in the subsequent diagonalization.
                ws = f.cache.bsp_data
                values = pair._values(s, ws).reshape(len(s), -1)
                monopole = (
                    values * np.tile((ws["grw"] / ws["gr"]).ravel(), 2)
                ) @ values.T
                _, tail = la.eigh(np.diag(energy[k]) + monopole, subset_by_index=(0, 3))
                fixed = np.vstack((fixed, tail.T))
        u, weights = _basis(amplitudes[k], fixed, n)
        x = (u.T @ s.reshape(len(s), -1)).reshape(n, 2, -1)
        if k == -1 and core @ u[:, 0] < 0:
            x[0] *= -1
            u[:, 0] *= -1
        spin[k] = x
        h[k] = (u.T * energy[k]) @ u
        tails[k] = float(weights[n - len(fixed) :] @ weights[n - len(fixed) :])
    return spin, h, tails


def _magnetic(f, spin, channels, sizes):
    """Sum signed ranks on the right before closing the shared left legs.

    The static field for a right pair is common to both parities. Angular
    weights keep their two triangle orientations and both current directions.
    """
    order = f.cache.bsp_data["ksp"]
    n = len(spin[-1])
    m = n * n
    plan = {}
    operators = {}
    for j, sector in enumerate(channels):
        for h, task in pr._plans(sector, j).items():
            if h not in operators:
                low, high = pr.trans._ordered(f.cache, h)
                operators[h] = (low, high, pr._kernel(*low))
            for bd, jobs in task.items():
                tasks = plan.setdefault(bd, {})
                for ac, ij, ex, w in jobs:
                    tasks.setdefault((j, ac, ij, ex), {})[h] = w
    out = [np.zeros((dim, dim)) for dim in sizes]
    for (b, d), tasks in plan.items():
        ranks = sorted({h for job in tasks.values() for h in job})
        current = pr._current(spin[b], spin[d], order)
        width = current.shape[1]
        panel = np.empty((len(ranks), 2, 2 * m, width))
        for i, h in enumerate(ranks):
            low, high, kernel = operators[h]
            panel[i, 0] = pr._apply(low, kernel, current, 6)
            panel[i, 1] = pr._apply(high, kernel.T, current, 6)
        coeff = np.zeros((len(tasks), 2, len(ranks), 2, 2))
        for i, job in enumerate(tasks.values()):
            for h, w in job.items():
                coeff[i, :, ranks.index(h)] = w.swapaxes(0, 1)
        y = coeff.reshape(len(tasks) * 2, -1) @ panel.reshape(len(ranks) * 4, -1)
        y = y.reshape(len(tasks), 2, m, width)
        for i, (j, (a, c), ij, ex) in enumerate(tasks):
            left = pr._current(spin[a], spin[c], order).reshape(2, m, width)
            product = left[0] @ y[i, 0].T + left[1] @ y[i, 1].T
            pr._add(out[j], channels[j], ij, n, j, ex, product)
        del panel, y
    for t, sector in zip(out, channels, strict=True):
        pr._finish(t, len(sector))
    return out


@dataclass(frozen=True)
class Result:
    """All stage spectra in Ha, radial contraction metadata and parent."""

    reference: pair.gw.Reference
    spinors: dict
    discarded_norms: dict
    stages: dict


def solve(
    result,
    *,
    nuclear_mass_me,
    lmax=5,
    radial=14,
    residual_p=True,
    fused=True,
    max_bytes=2**31,
):
    """Common contracted Coulomb response followed by matched two-electron CI.

    For a bare He-like DHF scalar nuclear potential. Use the same projected
    Breit, recoil, model self-energy and vacuum polarization as pair_relativistic.
    This entry point targets the two J=1 odd doublets below 1s4p.
    The radial rank retains the DHF 1s, ionic 1s and 2p/3p doublets plus
    leading orthogonal response vectors. By default also lock the first
    four p orbitals of the Z−1 Coulomb tail for each j. Setting
    residual_p=False drops that constraint. Setting fused=False performs the
    unfused rank contractions in each parity sector as a reference.
    """
    if type(residual_p) is not bool:
        raise ValueError("residual_p must be boolean")
    if (
        type(radial) is not int
        or radial < 6 + residual_p
        or type(lmax) is not int
        or lmax < 1
    ):
        raise ValueError("require lmax>=1 and radial>=7 (6 without residual tail)")
    if not np.isfinite(nuclear_mass_me) or nuclear_mass_me <= 0:
        raise ValueError("positive nuclear mass in electron masses required")
    spec = result.calculation_spec
    if (
        spec is None
        or spec.method != "DHF"
        or spec.engine != "bspline"
        or spec.corrections
        or spec.physics["screening_potential"] is not None
        or spec.state["subshells"] != ((1, -1, 2),)
    ):
        raise ValueError("require bare 1s² DHF reference")
    ws = result._bsp_data
    orders = 2 * lmax + 1
    n = radial
    width = ws["ns"] * ws["ksp"]
    dim = max((3 * lmax - 1) * n * n, orders * n * (n + 1) // 2)
    estimate = 8 * (
        5 * dim**2
        + 3 * width**2
        + 2 * (orders**2 + 8) * width * n * n
        + 40 * orders * ws["ns"] ** 2
    )
    if type(fused) is not bool:
        raise ValueError("fused must be boolean")
    if fused:
        estimate += (
            8
            * (orders + 1)
            * (width**2 + 4 * width * ws["ksp"] ** 2 + 8 * width * n * n)
        )
    if type(max_bytes) is not int or estimate > max_bytes:
        raise MemoryError("pair block budget exceeded")
    f = pair.gw.reference(result, lmax=lmax)
    try:
        gr = ws["gr"]
        potential = pair.gw.projected_poles.SampledNuclearPotential(
            gr,
            np.array([result._nuclear_potential(r) for r in gr.flat]).reshape(gr.shape),
        )
        spin, h, tails = _contract(f, potential, n, residual_p=residual_p)
        channels, ham = zip(*(pr._electric(f, spin, h, j) for j in (0, 1)), strict=True)
        primary = np.concatenate(
            [np.repeat((np.arange(n) == 0) & (a == -1), n) for a, _ in channels[1]]
        )
        lower = 2 * min(la.eigvalsh(v)[0] for v in h.values()) - 1

        def state():
            return pr._state(f, spin, channels, ham, lower, primary)

        data = {"dc": state()}
        if fused:
            mag = _magnetic(f, spin, channels, tuple(map(len, ham)))
            for j, t in enumerate(ham):
                t += mag[j]
            del mag
        else:
            for j, t in enumerate(ham):
                t += pr._magnetic(f, spin, channels[j], j, len(t))
        data["breit"] = state()
        nms = {
            k: pr.recoil.recoil_radial_matrix([(p, q, k) for p, q in x], ws, result.Z)
            for k, x in spin.items()
        }
        for j, t in enumerate(ham):
            t += (
                pr._one_body(nms, channels[j], j, len(t))
                + pr._sms(f, spin, channels[j], j, len(t))
            ) / nuclear_mass_me
        data["recoil"] = state()
        v = pr._radiative(f, spin, "shabaev" if result.Z >= 3 else "shabaev_local")
        for j, t in enumerate(ham):
            t += pr._one_body(v, channels[j], j, len(t))
        data["qed"] = state()
        return Result(f, spin, tails, data)
    finally:
        f.cache.release_shared_banks()
