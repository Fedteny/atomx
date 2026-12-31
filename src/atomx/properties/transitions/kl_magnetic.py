"""Stationary radial Dirac--Coulomb--Breit response of diagram K/L holes.

The no-pair projector is fixed at the bare Coulomb solution. Only spherical
radial variations are made. The result is an *increment* beyond the static
first-order Breit expectation, in Hartree. It excludes dynamic exchange,
radiative terms, recoil and correlation, including their orbital response.
"""

from dataclasses import dataclass

import numpy as np

from atomx.angular.coefficients import exchange_lambda
from atomx.corrections import dbsr_breit as db
from atomx.methods import mbpt, rpa
from atomx.numerics.bspline.convol import ConvolCache
from atomx.numerics.bspline.dirac_assembly import build_dirac_matrices
from atomx.numerics.radial_integration import _gauss_prefix_matrix
from atomx.properties.transitions.kl_manybody import LABELS


def _coefficients(kappas, occupations):
    """Static DBSR triangles for a diagonal jj configuration.

    The direct rank-0 SMU vanishes. In exchange order (i,j,j,i) all
    eight terms have either identical or transposed P_i Q_j sources.
    """
    n = len(kappas)
    same = np.zeros((2 * max(abs(k) for k in kappas) + 1, n, n))
    cross = np.zeros_like(same)
    for i, a in enumerate(kappas):
        ga = 2 * abs(a)
        for j in range(i, n):
            b = kappas[j]
            gb = 2 * abs(b)
            if i == j:
                factor = -occupations[i] * (occupations[i] - 1) / (2 * ga * (ga - 1))
            else:
                factor = -occupations[i] * occupations[j] / (ga * gb)
            for l in range(abs(ga - gb) // 2, (ga + gb) // 2):
                c = factor * db._cjk_squared(ga - 1, l, gb - 1)
                for k in (l - 1, l, l + 1):
                    w = db._smu(a, b, b, a, l, k)
                    if not any(w):
                        continue
                    cross[k, i, j] += c * (w[0] + w[3])
                    cross[k, j, i] += c * (w[1] + w[2])
                    same[k, i, j] += c * (w[4] + w[5])
                    same[k, j, i] += c * (w[6] + w[7])
    return same, cross


def _prefix(x, w, transpose=False):
    """Gauss-cell cumulative integral on the last two axes or its exact adjoint."""
    width = w.sum(axis=1)[:, None] / 2
    local = _gauss_prefix_matrix(w.shape[1])
    if transpose:
        # Each source cell contributes in full to all *later* target cells.
        after = np.cumsum(x.sum(axis=-1)[..., ::-1], axis=-1)[..., ::-1]
        out = width * (x @ local)
        out[..., :-1, :] += after[..., 1:, None] * w[:-1, :]
    else:
        before = np.cumsum((x * w).sum(axis=-1), axis=-1)
        out = width * (x @ local.T)
        out[..., 1:, :] += before[..., :-1, None]
    return out


def _basis_values(ws, comp):
    """Linear map from the padded coefficient vector to the native grid."""
    b = ws["bsp_" + comp]
    n = ws["ns"]
    out = np.zeros((*b.shape[:2], n))
    for cell in range(len(b)):
        m = min(b.shape[2], ws["ns" + comp] - cell)
        out[cell, :, cell : cell + m] = b[cell, :, :m]
    return out.reshape(-1, n)


class _Breit:
    def __init__(self, ws, kappas, q):
        self.w = ws["grw"]
        self.p, self.q = (_basis_values(ws, x) for x in ("p", "q"))
        same, cross = _coefficients(kappas, q)
        self.blocks = []
        for k, (d, c) in enumerate(zip(same, cross, strict=True)):
            i, j = np.where((d != 0) | (c != 0))
            if i.size:
                self.blocks.append(
                    (
                        i,
                        j,
                        d[i, j, None, None],
                        c[i, j, None, None],
                        ws["gr"] ** k,
                        self.w / ws["gr"] ** (k + 1),
                    )
                )

    def evaluate(self, x):
        p = x[:, 0] @ self.p.T
        q = x[:, 1] @ self.q.T
        density = (p[:, None, :] * q[None, :, :]).reshape(len(p), len(q), *self.w.shape)
        g = np.zeros_like(density)
        e = 0.0
        for i, j, d, c, inner, outer in self.blocks:
            z = density[i, j]
            y = d * z + c * density[j, i]
            v = outer * _prefix(inner * z, self.w)
            e += np.vdot(v, y)
            g[i, j] += d * v + inner * _prefix(y * outer, self.w, True)
            g[j, i] += c * v
        g = g.reshape(len(p), len(q), -1)
        gp = np.einsum("ijr,jr->ir", g, q) @ self.p
        gq = np.einsum("ijr,ir->jr", g, p) @ self.q
        return float(e), np.stack((gp, gq), axis=1)


class _Coulomb:
    def __init__(self, r, cache):
        self.cache = cache
        shells = r.subshells
        self.q = q = np.array([x.occupation for x in shells])
        self.pairs = np.outer(q, q) - np.diag(q)
        self.terms = []
        self.h0 = {}
        for i, a in enumerate(shells):
            if a.kappa not in self.h0:
                self.h0[a.kappa] = build_dirac_matrices(
                    r._bsp_data["ns"], a.kappa, r.Z, r._bsp_data, r._nuclear_potential
                )[0]
            for j, b in enumerate(shells[: i + 1]):
                ga = 2 * abs(a.kappa)
                gb = 2 * abs(b.kappa)
                for k in mbpt._allowed_k_range(a.kappa, b.kappa):
                    if i == j and k == 0:
                        continue
                    w = (
                        self.pairs[i, j]
                        * exchange_lambda(a.kappa, b.kappa, k)
                        / (ga * (gb - int(i == j)))
                    )
                    if w:
                        self.terms.append((i, j, k, w))
        self.kappas = [s.kappa for s in shells]

    def evaluate(self, x):
        # Each two-body radial term is homogeneous of degree four, so
        # its value follows by contracting its orbital derivative once.
        g = np.zeros_like(x)
        for j, v in enumerate(x):
            field = rpa._hole_potential(v, v, self.cache, 0)
            g += self.pairs[:, j, None, None] * np.einsum(
                "cab,icb->ica", field, x, optimize=True
            )
        for i, j, k, w in self.terms:
            field = rpa._hole_potential(x[i], x[j], self.cache, k)
            g[i] -= w * np.einsum("cab,cb->ca", field, x[j])
            if j != i:
                g[j] -= w * np.einsum("cab,cb->ca", field, x[i])
        e = np.vdot(g, x) / 2
        for i, k in enumerate(self.kappas):
            one = self.q[i] * (self.h0[k] @ x[i].ravel())
            e += one @ x[i].ravel()
            g[i] += one.reshape(x[i].shape)
        return float(e), 2 * g


def _rotate(count, occupied_pairs, x):
    """First occupied columns of a Cayley rotation and reverse derivative."""
    i, j = occupied_pairs
    m = len(i)
    a = np.zeros((count, count))
    a[i, j] = x[:m]
    a[j, i] = -x[:m]
    b = x[m:].reshape(-1, count) / 2
    top = np.linalg.inv(np.eye(count) - a / 2 + b.T @ b)
    low = b @ top
    u = np.vstack((2 * top - np.eye(count), 2 * low))

    def adjoint(g):
        y = top.T @ (g[:count] + b.T @ g[count:])
        z = g[count:] - b @ y
        left = y @ top.T
        return np.r_[(left - left.T)[i, j], (z @ top.T - low @ y.T).ravel()]

    return u, adjoint


@dataclass
class _Block:
    indices: list
    coefficients: np.ndarray
    metric: np.ndarray
    energies: np.ndarray
    occupations: np.ndarray

    def chart(self, limit, mix):
        n = len(self.indices)
        q = self.occupations
        i, j = np.tril_indices(n, -1)
        mask = (q[i] != q[j]) & mix
        i, j = i[mask], j[mask]
        size = n + np.count_nonzero(self.energies[n:] < limit)
        e = self.energies[:size]
        diagonal = (
            2
            * np.r_[(q[j] - q[i]) * (e[i] - e[j]), ((e[n:, None] - e[:n]) * q).ravel()]
        )
        if not np.all(np.isfinite(diagonal) & (abs(diagonal) > 1e-10)):
            raise ValueError("degenerate occupied rotation or virtual gap")
        return self.coefficients[:, :size], (i, j), diagonal


def _blocks(result, cache):
    shells = result.subshells
    groups = {}
    for i, s in enumerate(shells):
        groups.setdefault(s.kappa, []).append(i)
    fields = mbpt._build_closed_shell_focks(
        result, groups, cache=cache, potential_mode="VN", factored_exchange=True
    )
    for k, idx in groups.items():
        h, s = fields.pop(k)
        occ, virt = mbpt._virtual_basis_from_fock(result, k, h, s, None, True)
        if len(occ) != len(idx) or not virt:
            raise ValueError("invalid no-pair space")
        e = np.array([energy for p, q, energy in occ + virt])
        n = len(idx)
        if e[n] <= max(e[:n]) or not np.all(np.diff(e[n:]) > 0):
            raise ValueError("invalid virtual ladder")
        c = np.column_stack([np.r_[p, q] for p, q, _ in occ + virt])
        # Keep the original occupied gauge exactly. Reimpose the metric
        # constraints without changing any prefix span of the virtuals.
        a, v = c[:, :n], c[:, n:]
        v -= a @ (a.T @ s @ v)
        v[:] = np.linalg.solve(np.linalg.cholesky(v.T @ s @ v), v.T).T
        if not np.max(abs(c.T @ s @ c - np.eye(len(e)))) < 1e-7:
            raise ArithmeticError("inconsistent Dirac metric")
        yield _Block(idx, c, s, e, np.array([shells[i].occupation for i in idx]))


class MagneticResponse:
    """Fixed positive-branch radial response for a converged KL vacancy."""

    def __init__(self, result, hole):
        expected = LABELS.get(hole)
        shells = result.subshells
        if (
            expected is None
            or not result.converged
            or not 0 <= result.residual <= 1e-9
            or not 0
            <= result.solver_diagnostics["undamped_orbital_update_norm"]
            <= 1e-8
            or [s.label for s in shells if s.occupation != 2 * abs(s.kappa)]
            != [expected]
            or not all(
                s.occupation == 2 * abs(s.kappa) - int(s.label == expected)
                for s in shells
            )
            or sum(s.occupation for s in shells) != result.Z - 1
            or result.solver_diagnostics["_core_hole_rotation_mode"]
            != "local_stationary_v1"
            or result.solver_diagnostics["_breit_provenance"]["mode"] != "dbsr_hf"
            or result.correction_application.stage != "post_scf"
        ):
            raise ValueError(
                "require a converged Coulomb one-hole reference with post-SCF static Breit"
            )
        self.ws = ws = result._bsp_data
        cache = ConvolCache(ws)
        self.dc = _Coulomb(result, cache)
        self.breit = _Breit(ws, self.dc.kappas, self.dc.q)
        self.blocks = list(_blocks(result, cache))
        self.reference = (
            result.correction_application.base_energy,
            result.energy_components["E_Breit"],
        )
        chart = self.chart()
        x = self.unpack(chart, np.zeros_like(chart[1]))[0]
        a = self.dc.evaluate(x)[0]
        b = self.breit.evaluate(x)[0]
        if (
            not abs(a - self.reference[0]) < 1e-8
            or not abs(b - self.reference[1]) < 1e-9
        ):
            raise ValueError(
                f"inconsistent Coulomb or Breit reference {a - self.reference[0]}, {b - self.reference[1]}"
            )

    def chart(self, limit=np.inf, mix=True):
        if not limit > 0 or type(mix) is not bool:
            raise ValueError("invalid positive-energy limit or rotation policy")
        charts = [b.chart(limit, mix) for b in self.blocks]
        return charts, np.concatenate([c[2] for c in charts])

    def unpack(self, chart, angles):
        charts, diag = chart
        if angles.shape != diag.shape or not np.all(np.isfinite(angles)):
            raise ValueError("invalid radial rotation parameters")
        x = np.empty((len(self.dc.q), 2, self.ws["ns"]))
        reverse = []
        offset = 0
        for block, (c, pairs, d) in zip(self.blocks, charts, strict=True):
            idx = block.indices
            u, adj = _rotate(len(idx), pairs, angles[offset : offset + len(d)])
            offset += len(d)
            x[idx] = (c @ u).T.reshape(len(idx), 2, -1)
            reverse.append((idx, c, adj))

        def pull(g):
            return np.concatenate(
                [adj(c.T @ g[idx].reshape(len(idx), -1).T) for idx, c, adj in reverse]
            )

        return x, pull

    def evaluate(self, chart, angles):
        x, pull = self.unpack(chart, angles)
        e, g = self.dc.evaluate(x)
        b, d = self.breit.evaluate(x)
        return e, b, pull(g), pull(d)

    def solve(self, coupling=1.0, *, limit=np.inf, mix=True):
        """Follow the local one-hole stationary branch with signed denominators.

        Solve the full gradient equation by multisecant iterations in scaled
        angles. The sign of each curvature is retained, including downward
        variations between the excited hole and a more weakly bound shell.
        """
        if not 0 <= coupling <= 1:
            raise ValueError("static exchange coupling outside [0,1]")
        chart = self.chart(limit, mix)
        d = chart[1]
        scale = np.sqrt(abs(d))
        y = np.zeros_like(d)
        steps = []
        residuals = []
        for it in range(1, 81):
            x = y / scale
            e, b, g, q = self.evaluate(chart, x)
            grad = g + coupling * q
            residual = np.linalg.norm(grad)
            if not np.isfinite(residual) or np.linalg.norm(x) > 0.1:
                raise ArithmeticError(f"lost local vacancy branch {it} {residual}")
            if residual < 1e-7:
                break
            r = grad * np.sign(d) / scale
            steps.append(y - r)
            residuals.append(r)
            if len(steps) > 12:
                del steps[0], residuals[0]
            y = steps[-1]
            if len(steps) > 1:
                dr = np.stack(residuals[:-1], axis=1) - r[:, None]
                v = np.linalg.lstsq(dr, -r, rcond=1e-13)[0]
                y = y + (np.stack(steps[:-1], axis=1) - y[:, None]) @ v
        else:
            raise ArithmeticError(f"unresolved static response {residual}")
        rotated, _ = self.unpack(chart, x)
        gram = 0.0
        retained = 1.0
        for block in self.blocks:
            i = block.indices
            u = rotated[i].reshape(len(i), -1)
            gram = max(gram, np.max(abs(u @ block.metric @ u.T - np.eye(len(i)))))
            overlap = u @ block.metric @ block.coefficients[:, : len(i)]
            retained = min(retained, np.min(np.diag(overlap) ** 2))
        if not (gram < 1e-7 and retained >= 0.99):
            raise ArithmeticError("changed vacancy identity")
        return x, dict(
            dc_Ha=e,
            breit_Ha=b,
            dc_gradient_Ha=np.linalg.norm(g),
            breit_gradient_Ha=np.linalg.norm(q),
            dc_change_Ha=e - self.reference[0],
            breit_change_Ha=b - self.reference[1],
            response_Ha=e - self.reference[0] + coupling * (b - self.reference[1]),
            gradient_Ha=residual,
            dimension=len(x),
            occupied_rotations=int(sum(len(p[0]) for _, p, _ in chart[0])),
            gram=gram,
            minimum_retained=retained,
            angle_norm=np.linalg.norm(x),
            iterations=it,
        )
