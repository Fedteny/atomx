"""Joint hole, closed spectator and singlet optimization for a bright CT mode.

Each configuration replaces a column of an optimized closed determinant O
by a particle in a fixed k-dimensional subspace P of ground virtuals.
The normalized real singlet matrix X is block diagonal: the leading NTO
promotion is an anchor and *all* remaining holes may couple to P[:,1:].
Keep the anchor hole and P fixed. Vary every other occupied direction into
the virtual complement of P. Each promoted determinant is orthogonal to
the ground determinant even after the spectators move.

This restricted orbital-optimized singles model includes the frozen-pair
ansatz. It is not CASSCF. It uses the same static incremental bath as
ce_coherent. Never add this separate variational energy to the TDHF root.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, eigh, solve_triangular

from atomx.constants import HARTREE_EV
from docs.branch_physics import ce_bath, ce_coherent


def _factor(mf):
    """Real symmetric Z[AO,aux,AO], flattened for the closed-shell exchange."""
    from pyscf import lib

    df = mf.with_df
    n, aux = mf.mol.nao, df.get_naoaux()
    # Bound all full AO batches and temporary transforms, distinct from SCF.
    estimate = 8 * 8 * aux * n**2
    if estimate > 8 * 1024**3:
        raise MemoryError("joint orbital workspace exceeds 8 GiB")
    z = np.empty((n, aux, n))
    i = 0
    for block in df.loop(blksize=32):
        if np.iscomplexobj(block) or block.shape[1] != n * (n + 1) // 2:
            raise ValueError("real packed DF factors required")
        z[:, i : i + len(block)] = lib.unpack_tril(block).transpose(1, 0, 2)
        i += len(block)
    if i != aux or not np.isfinite(z).all():
        raise ValueError("invalid DF factors")
    return z, estimate


def _gram(u):
    v = u.reshape(len(u), -1)
    return v @ v.T


def _oriented(a):
    """Retain an orientation-preserving graph chart relative to the ground state."""
    n = a.shape[1]
    l = cholesky(np.eye(n) + a.T @ a, lower=True)
    return solve_triangular(l, np.eye(n), lower=True).T


def _pullback(g, v, a, m):
    """Derivative through Q=(O+Va)M, M=chol(I+a.T a)^(-T).

    g here is Q.T times the Euclidean gradient and v is V.T times that
    gradient. Only the upper triangle of Q.T g contributes to dM.
    """
    upper = np.triu(g, 1)
    sym = upper + upper.T + np.diag(np.diag(g))
    return (v - a @ m @ sym) @ m.T


class _Chart:
    def __init__(self, mf, occ, vir, density, bath, pairs):
        s, o, v, w = ce_coherent._frame(mf, occ, vir, density, pairs, bath)
        if not (1 < pairs <= 3 and pairs < v.shape[1]):
            raise ValueError("need two or three particles and a virtual complement")
        if w[0] - w[1] < 1e-8 * w[0]:
            raise ValueError("unresolved anchor pair")
        f = mf.get_fock()
        eo, u = eigh(o[:, 1:].T @ f @ o[:, 1:])
        ev, t = eigh(v[:, pairs:].T @ f @ v[:, pairs:])
        self.o = np.column_stack((o[:, 0], o[:, 1:] @ u))
        self.r = v[:, pairs:] @ t
        self.p = v[:, :pairs]
        self.x0 = np.zeros((len(eo) + 1, pairs))
        self.x0[0, 0] = w[0]
        self.x0[1:, 1:] = u.T[:, : pairs - 1] * w[1:pairs]
        self.x0 /= np.linalg.norm(self.x0)
        self.retained = float(w[:pairs] @ w[:pairs] / (w @ w))
        # Scaling is purely numerical. Unit amplitude fixes the chart of
        # the normalized leading promotion. No shifts enter any energy.
        self.oz = 1 / np.sqrt(4 * (ev[:, None] - eo))
        self.cx = 1 / np.sqrt(
            2 * (np.diag(self.p[:, 1:].T @ f @ self.p[:, 1:]) - eo[:, None])
        )
        self.initial = np.r_[
            np.zeros(self.oz.size), (self.x0[1:, 1:] / self.x0[0, 0] / self.cx).ravel()
        ]
        self.s = s
        self.position = mf.mol.intor_symmetric("int1e_r", comp=3)
        self.bath = bath
        self.f = f
        self.ref = 2 * self.o @ self.o.T
        self.z, self.memory = _factor(mf)
        self.up = self.z @ self.p
        self.pp = np.einsum("iaj,ik->akj", self.up, self.p)
        self.reference_exchange = _gram(self.z @ self.o)
        self.steps = 0
        self.cache = None

    def unpack(self, x):
        a = x[: self.oz.size].reshape(self.oz.shape) * self.oz
        m = _oriented(a)
        o = np.column_stack((self.o[:, 0], (self.o[:, 1:] + self.r @ a) @ m))
        c = np.zeros_like(self.x0)
        c[0, 0] = 1.0
        c[1:, 1:] = x[self.oz.size :].reshape(self.cx.shape) * self.cx
        return o, c / np.linalg.norm(c), a, m

    def _fields(self, o, c):
        """Relative RHF response and exact configuration term.

        d0=2 O O.T-Dground, delta=P X.T X P.T - Y Y.T, Y=O X.
        Use F0+G(d0) for the promotion energy and F0+G(d0+delta)
        for closed rotations. The bath acts only once on d0+delta.
        """
        from pyscf import lib

        p = self.p
        y = o @ c
        d0 = 2 * o @ o.T - self.ref
        pc = p @ c.T
        delta = pc @ pc.T - y @ y.T
        d = d0 + delta
        uo = self.z @ o
        uy = uo @ c

        def hartree(dm):
            return np.einsum("iaj,a->ij", self.z, np.einsum("iaj,ij->a", self.z, dm))

        g0 = hartree(d0) - (_gram(uo) - self.reference_exchange)
        # X.T X = R.T R. Use all columns, even for rank-deficient X.
        particle = np.linalg.qr(c, mode="r").T
        gd = hartree(delta) + 0.5 * (_gram(uy) - _gram(self.up @ particle))
        bar = self.f + g0
        pol = 0.0
        if self.bath is not None:
            charge = self.bath @ ce_bath._pair(d)
            pol = -0.5 * float(charge @ charge)
            bar = bar - lib.unpack_tril(self.bath.T @ charge)
        # T(Y)=2 sum_b tr(Y.T Z_b P)^2 - tr(Y.T Z_b Y P.T Z_b P).
        # W below is one half of its derivative with respect to Y.
        tr = np.einsum("iaj,ij->a", self.up, y)
        w = 2 * np.einsum("iaj,a->ij", self.up, tr) - np.einsum(
            "iaj,ajk->ik", uy, self.pp
        )
        e = np.vdot(d, self.f) + np.vdot(0.5 * d0 + delta, g0) + np.vdot(y, w) + pol
        gh = bar @ y - w
        go = 4 * (bar + gd) @ o - 2 * gh @ c.T
        gc = 2 * (c @ (p.T @ bar @ p) - o.T @ gh)
        return float(e), go, gc, pol

    def value(self, x):
        if self.cache is not None and np.array_equal(x, self.cache):
            return self.energy, self.grad.copy()
        o, c, a, m = self.unpack(x)
        e, go, gc, pol = self._fields(o, c)
        go = go[:, 1:]
        u = o[:, 1:].T @ go
        v = self.r.T @ go
        ga = _pullback(u, v, a, m)
        gc[0, 1:] = 0
        gc[1:, 0] = 0
        gc -= np.vdot(c, gc) * c
        # In the orthonormal [Oref[:,1:],R] coordinates project out the
        # optimized occupied subspace. Other occupied rotations are gauge.
        self.orbital = float(
            np.linalg.norm(np.vstack((self.o[:, 1:].T @ go - m @ u, v - a @ m @ u)))
        )
        self.coefficient = float(np.linalg.norm(gc) * 0.5)
        self.grad = np.r_[
            (ga * self.oz).ravel(), (gc[1:, 1:] * c[0, 0] * self.cx).ravel()
        ]
        self.energy = e
        self.pol = pol
        self.cache = x.copy()
        self.steps += 1
        return e, self.grad.copy()

    def observe(self, x):
        o, c, _, _ = self.unpack(x)
        b = self.o.T @ self.s @ o
        weight = np.linalg.det(b) ** 2
        # Inverse overlap selects the appropriate signed spectator minor.
        overlap = weight * np.vdot(c, np.linalg.solve(b, self.x0))
        bra = self.o @ np.linalg.inv(b).T
        dipole = (
            np.sqrt(2.0)
            * weight
            * np.einsum("aij,ij->a", bra.T @ self.position @ self.p, c)
        )
        return float(overlap), dipole


def _stationary(model):
    """Anderson acceleration of the scaled gradient, tracked on the full wavefunction.

    No line search on the nearly stationary total energy. Keep 15 iterates
    and check the true unscaled orbital and CSF residuals at every update.
    Full Hessian stability is not asserted for this restricted stationary point.
    """
    xs, gs = [], []
    lowest = 1.0
    x = model.initial
    for _ in range(120):
        energy, g = model.value(x)
        overlap, _ = model.observe(x)
        if not (energy > 0 and overlap**2 > 0.5):
            raise ArithmeticError("lost bright singlet branch")
        lowest = min(lowest, overlap**2)
        if model.orbital < 1e-8 and model.coefficient < 1e-9:
            return x, lowest
        xs = (xs + [x])[-15:]
        gs = (gs + [g])[-15:]
        dx, dg = np.diff(xs, axis=0), np.diff(gs, axis=0)
        fit = np.linalg.lstsq(dg.T, g, rcond=None)[0]
        x = x - g - fit @ (dx - dg)
    raise ArithmeticError(
        f"joint residuals {model.orbital:.3e}, {model.coefficient:.3e} after {model.steps} calls"
    )


def evaluate(mf, occ, vir, density, *, bath=None, pairs=3):
    """Optimize the anchored, normalized real singlet on its majority branch."""
    start = perf_counter()
    model = _Chart(mf, occ, vir, density, bath, pairs)
    initial, _ = model.value(model.initial)
    x, lowest = _stationary(model)
    energy = model.energy
    overlap, dipole = model.observe(x)
    o, c, _, _ = model.unpack(x)
    frame = np.column_stack((o, model.p))
    defect = np.linalg.norm(frame.T @ model.s @ frame - np.eye(frame.shape[1]))
    ground = np.linalg.norm(model.o.T @ model.s @ model.p)
    if not (
        0 < energy <= initial + 1e-8
        and overlap**2 > 0.5
        and defect < 1e-9
        and ground < 1e-9
    ):
        raise ArithmeticError("collapse, branch loss or orbital metric failure")
    return dict(
        status="anchored variational singles",
        pairs=pairs,
        configurations=1 + model.cx.size,
        orbital_rotations=model.oz.size,
        retained_fraction=model.retained,
        initial_Ha=initial,
        relaxed_Ha=energy,
        relaxed_eV=energy * HARTREE_EV,
        relaxed_bath_Ha=model.pol,
        initial_final_overlap=overlap,
        min_fidelity=lowest,
        coefficient_gradient_Ha=model.coefficient,
        gradient_Ha=model.orbital,
        transition_dipole_au=dipole.tolist(),
        oscillator_strength=float((2 / 3) * energy * (dipole @ dipole)),
        ground_exclusion=float(ground),
        metric_residual=float(defect),
        anchor_weight=float(c[0, 0] ** 2),
        singular_values=np.linalg.svd(c, compute_uv=False).tolist(),
        cycles=model.steps,
        stability="full Hessian not checked",
        workspace_bytes=model.memory,
        wall_s=perf_counter() - start,
    )
