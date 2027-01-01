"""Three state-specific attachment calculations sharing a D2 exchange kernel.

Same constrained functional as ce_relax. In a real spatial D2 basis and
for time-even doublet ensembles, every invariant spinor block is
X_pq U_p U_q^dagger, where X is real symmetric. The spin gauges U are
I for A and i times the Pauli matrix on the corresponding axis for B.
All four spin components survive. A broken D2 symmetry is an error here.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np
from numba import njit
from scipy.linalg import block_diag, cholesky, eigh, qr, solve_triangular

from docs.branch_physics import ce_modes, ce_relax, ce_response


def _gauges():
    # PySCF D2 ordering A, B1(z), B2(y), B3(x) in the local frame.
    sigma = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    local = np.einsum("da,ast->dst", ce_modes._AXES[::-1], sigma)
    return np.concatenate((np.eye(2)[None], 1j * local))


def _vector(pair, labels, nocc):
    """Factor both partners simultaneously, independent of their U(2) gauge."""
    n = len(labels)
    if pair.shape != (2 * n, 2) or not np.allclose(
        pair.conj().T @ pair, np.eye(2), atol=1e-10, rtol=0
    ):
        raise ValueError("expected orthonormal doublet")
    u = _gauges()[labels]
    p = pair.reshape(2, n, 2).transpose(1, 0, 2)
    rows = u.conj().transpose(0, 2, 1) @ p
    norms = np.linalg.norm(rows, axis=(1, 2)) / np.sqrt(2)
    j = np.argmax(norms)
    w = rows[j] / norms[j]
    x = np.einsum("ij,pij->p", w.conj(), rows).real * 0.5
    if (
        not np.linalg.norm(rows - x[:, None, None] * w) < 1e-10
        or not np.linalg.norm(p[:nocc]) < 1e-9
    ):
        raise ValueError("doublet is occupied or violates D2 spin symmetry")
    return x / np.linalg.norm(x)


def _rotation(aux):
    """Rotate Cholesky-whitened Coulomb factors into their exact irreps."""
    from pyscf import symm

    basis, labels = symm.basis.symm_adapted_basis(aux, "D2", coordinates=ce_modes._AXES)
    metric = aux.intor("int2c2e", hermi=1)
    lower = cholesky(metric, lower=True)
    columns = []
    irreps = []
    for x, k in zip(basis, labels, strict=True):
        r = solve_triangular(
            cholesky(x.T @ metric @ x, lower=True), x.T @ lower, lower=True
        )
        columns.append(r)
        irreps.extend([k] * len(r))
    t = np.vstack(columns)
    error = np.linalg.norm(t.T @ t - np.eye(len(metric)))
    if not error < 1e-8:
        raise ArithmeticError("nonorthogonal D2 auxiliary rotation")
    return t, np.array(irreps), float(error)


@njit(cache=True)
def _exchange(i, j, scale, sign, index, labels, grams):
    """Exact Coulomb-to-exchange permutation in normalized pair coordinates.

    Gram columns have no symmetry weights. Input and output pair vectors
    include sqrt(2) on distinct indices. Spin antisymmetry reverses the
    second term for the three vector irreps.
    """
    out = np.empty((len(i), len(i)))
    for a in range(len(i)):
        p = i[a]
        q = j[a]
        for b in range(a + 1):
            r = i[b]
            s = j[b]
            g = labels[p] ^ labels[r]
            h = labels[p] ^ labels[s]
            k = (
                grams[g][index[q, s], index[p, r]]
                + sign * grams[h][index[p, s], index[q, r]]
            )
            out[a, b] = out[b, a] = scale[a] * scale[b] * k
    return out


def _kernels(frame, aux, labels, coords, *, constructor=None):
    i, j, g = coords
    t, aux_labels, err = _rotation(aux)
    if len(t) != len(frame.df):
        raise ValueError("require full-rank Cholesky density fitting")
    df = t @ frame.df[:, i, j]
    leak = np.linalg.norm(df[g != aux_labels[:, None]])
    if not leak < 1.0e-8:
        raise ValueError("DF factors violate D2 symmetry")
    n = len(labels)
    index = np.empty((n, n), dtype=np.int32)
    groups = []
    grams = []
    for k in range(4):
        region = slice(g.searchsorted(k), g.searchsorted(k + 1))
        groups.append(region)
        p, q = i[region], j[region]
        index[p, q] = index[q, p] = np.arange(len(p))
        v = df[aux_labels == k, region]
        grams.append(v.T @ v)
    del df
    size = groups[0].stop
    field = frame.bath.reshape(-1, n, n)
    fields = field[:, i[:size], j[:size]]
    off = 0.0
    if len(field):
        # ||F_0.T F_other||_F = ||R_0 F_other||_F, using a thin QR.
        r = np.linalg.qr(fields.T, mode="r")
        off = np.linalg.norm(r @ field[:, i[size:], j[size:]])
        if not off < 1.0e-9:
            raise ValueError("polarization response breaks D2 symmetry")
    weight = np.where(i == j, 1.0, np.sqrt(2.0))
    kernels = []
    for k, region in enumerate(groups):
        if constructor is not None:
            kernels.append(
                constructor(
                    i[region],
                    j[region],
                    weight[region],
                    1 if k == 0 else -1,
                    index,
                    labels,
                    tuple(grams),
                )
            )
            continue
        h = -_exchange(
            i[region],
            j[region],
            weight[region] / np.sqrt(2.0),
            1 if k == 0 else -1,
            index,
            labels,
            tuple(grams),
        )
        if k == 0:
            h += 2 * weight[region, None] * grams[0] * weight[None, region]
        kernels.append(h)
    report = dict(
        rotation_error=err,
        df_forbidden=float(leak),
        bath_forbidden=float(off),
        sector_sizes=[len(a) for a in kernels],
    )
    return groups, kernels, fields * weight[None, :size], report


class _Batch:
    """One density metric and one immutable fully contracted DF map per reference."""

    def __init__(self, mf, active, bath):
        t0 = perf_counter()
        ce_response._spaces(mf, active)
        if mf.mo_coeff.shape[1] != mf.mol.nao:
            raise ValueError("complete molecular orbital space required")
        m, labels, canonical = ce_modes.canonical(mf)
        n = len(labels)
        x, y = np.tril_indices(n)
        g = labels[x] ^ labels[y]
        order = np.lexsort((y, x, labels[y], labels[x], g))
        i, j, g = x[order], y[order], g[order]
        nf = 0 if bath is None else len(bath)
        na = mf.with_df.get_naoaux()
        count = np.bincount(g, minlength=4)
        # Two pair maps and block temporaries, DF/field transforms and spinors.
        estimate = 8 * (
            2 * int(count @ count)
            + 3 * int(max(count)) ** 2
            + (4 * na + 4 * nf + 512) * n**2
            + 6 * na**2
        )
        if estimate > 5 * 1024**3:
            raise MemoryError("packed exchange workspace exceeds 5 GiB")
        frame = ce_relax._Frame(m, active, bath)
        self.nocc = frame.nocc
        self.labels = labels
        self.active = block_diag(frame.active, frame.active)
        self.p0 = frame.p0[:n, :n]
        self.fock = frame.fock[:n, :n].copy()
        off = labels[:, None] != labels
        defect = np.linalg.norm(self.fock[off])
        if not defect < 1e-9:
            raise ValueError("D2-incompatible one-body field")
        self.fock[off] = 0
        u = _gauges()
        pair = u[labels[i]] @ u[labels[j]].conj().transpose(0, 2, 1)
        phase = np.einsum("pij,pij->p", pair, u[g].conj()).real * 0.5
        if not np.allclose(abs(phase), 1, rtol=0, atol=1e-12):
            raise ArithmeticError("incompatible spin and D2 phases")
        self.weights = np.where(i == j, 1.0, np.sqrt(2.0)) * np.sign(phase)
        self.i, self.j = i, j
        self.groups, self.kernels, self.fields, self.report = _kernels(
            frame, m.with_df.auxmol, labels, (i, j, g)
        )
        self.report.update(
            canonical_error=canonical,
            fock_forbidden=float(defect),
            workspace_bytes=estimate,
            build_s=perf_counter() - t0,
        )

    def field(self, d):
        """Apply bare J-K and classical response to all unconverged states."""
        if (
            d.ndim != 3
            or d.shape[1:] != self.fock.shape
            or np.iscomplexobj(d)
            or not np.allclose(d, d.transpose(0, 2, 1), rtol=0, atol=1e-10)
        ):
            raise ValueError("real symmetric densities required")
        x = np.ascontiguousarray(d[:, self.i, self.j].T * self.weights[:, None])
        y = np.empty_like(x)
        for sl, op in zip(self.groups, self.kernels, strict=True):
            y[sl] = op @ x[sl]
        y /= self.weights[:, None]
        g = np.empty(d.shape)
        g[:, self.i, self.j] = g[:, self.j, self.i] = y.T
        sl = self.groups[0]
        u = 2 * (self.fields @ x[sl])
        b = np.zeros_like(g)
        v = -(self.fields.T @ u) / self.weights[sl, None]
        i, j = self.i[sl], self.j[sl]
        b[:, i, j] = b[:, j, i] = v.T
        return g, b, -0.5 * np.sum(u**2, axis=0)


def _solve(batch, vectors):
    """Batch the field updates but keep the independent DIIS histories."""
    from pyscf import lib

    start = perf_counter()
    count = batch.nocc
    cores = np.repeat(batch.p0[None], len(vectors), axis=0)
    valence = 0.5 * vectors[:, :, None] * vectors[:, None, :]
    q = [qr(v[:, None], mode="full")[0][:, 1:] for v in vectors]
    diis = [lib.diis.DIIS() for _ in vectors]
    for d in diis:
        d.space = 10
    active = list(range(len(vectors)))
    results = [None] * len(vectors)
    time_field = 0.0
    steps = []
    for cycle in range(1, 61):
        steps.append(len(active))
        delta = cores[active] - batch.p0
        t0 = perf_counter()
        g, b, polar = batch.field(delta + valence[active])
        time_field += perf_counter() - t0
        if cycle == 1:
            gv = g
            bare = polar
        waiting = []
        for j, k in enumerate(active):
            c = q[k]
            f = c.T @ (batch.fock + g[j] + b[j]) @ c
            p = c.T @ cores[k] @ c
            err = f @ p - p @ f
            residual = np.linalg.norm(err)
            if residual < 1e-7:
                energies, states = eigh(f)
                gap = energies[count] - energies[count - 1]
                occupied = states[:, :count]
                if (
                    gap > 0
                    and np.sqrt(2.0) * np.linalg.norm(p - occupied @ occupied.T) < 1e-6
                ):
                    change = (
                        2 * np.vdot(delta[j], batch.fock + 0.5 * (g[j] + gv[k]))
                        + polar[j]
                    )
                    if not change <= bare[k] + 1e-9:
                        raise ArithmeticError(
                            "constrained relaxation raised the energy"
                        )
                    results[k] = dict(
                        cycles=cycle,
                        gradient_Ha=float(residual),
                        gap_Ha=float(gap),
                        exclusion=float(
                            np.sqrt(2.0) * np.linalg.norm(cores[k] @ vectors[k])
                        ),
                        core_change=float(np.sqrt(2.0) * np.linalg.norm(delta[j])),
                        frozen_Ha=float(2 * np.vdot(valence[k], batch.fock)),
                        frozen_bath_Ha=float(bare[k]),
                        relaxed_bath_Ha=float(polar[j]),
                        relaxation_Ha=float(change),
                    )
                    continue
            # The full spinor commutator has twice the squared norm.
            ext = diis[k].update(f, np.sqrt(2.0) * err)
            orbitals = c @ eigh(ext)[1][:, :count]
            cores[k] = orbitals @ orbitals.T
            waiting.append(k)
        if not waiting:
            break
        active = waiting
    else:
        raise ArithmeticError("constrained spinor core relaxation did not converge")
    batch.report.update(
        field_s=time_field, cycles_batch_sizes=steps, solve_s=perf_counter() - start
    )
    return results


def shifts(gas, cluster, cg, active, orbs, bsp, h, *, bath=None):
    """Same fixed-pair shifts as ce_relax.shifts, specialized to D2.

    All three states must be isolated Kramers doublets of the same
    Hamiltonian and the DF factors must be full-rank Cholesky factors.
    Timings belong to the shared batch, never apportion them per state.
    """
    start = perf_counter()
    if any(v.ndim != 2 or v.shape[1] != 12 for v in (cg, active)):
        raise ValueError("expected matched 4f and 5d frames")
    pairs = ce_relax._pairs(orbs, bsp, np.asarray(h))
    values = []
    report = {"batch": {}}
    for name, mf, orbitals, ext in (
        ("gas", gas, cg, None),
        ("cluster", cluster, active, bath),
    ):
        batch = _Batch(mf, orbitals, ext)
        vectors = np.array(
            [_vector(batch.active @ p, batch.labels, batch.nocc) for p in pairs]
        )
        results = _solve(batch, vectors)
        report[name] = results
        report["batch"][name] = batch.report
        values.append(np.array([r["relaxation_Ha"] for r in results]))
        del batch
    report["wall_s"] = perf_counter() - start
    return values[1] - values[0], report
