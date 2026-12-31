"""Simultaneous radial updates for a closed parent and its K or 2p vacancies."""

from itertools import combinations_with_replacement

import numpy as np

from atomx.angular.coefficients import exchange_lambda
from atomx.config.jj_coupling import JJConfig
from atomx.methods import compact_poles as cp
from atomx.methods import dirac_fock as df
from atomx.numerics.bspline import convol
from atomx.numerics.bspline import dirac_assembly as da
from atomx.numerics.bspline.exchange_reuse import SnapshotExchangeCache
from atomx.numerics.bspline.shell_exchange import direct_field


class EqualGridCache(SnapshotExchangeCache):
    """One geometry bank for all component pairs on identical spline grids."""

    def __init__(self, ws):
        if (
            ws["ksp"] != ws["ksq"]
            or not np.array_equal(ws["bsp_p"], ws["bsp_q"])
            or not np.array_equal(ws["tp"], ws["t"])
        ):
            raise ValueError("need identical radial splines")
        super().__init__(ws)

    def get_coulomb_factors(self, k, itype="pppp"):
        if itype not in ("pppp", "qqqq", "pqpq", "qpqp"):
            raise ValueError("invalid radial block")
        return super().get_coulomb_factors(k, "pppp")

    def transition(self, a, b, rank):
        n, ks = self.bsp_data["ns"], self.bsp_data["ksp"]
        rho = convol._density_sym(a.p, b.p, n, ks) + convol._density_sym(
            a.q, b.q, n, ks
        )
        f = self.get_coulomb_factors(rank)
        band = convol._convol_case1_semiseparable_t(*f, rho, n, ks, ks)
        out = np.zeros((n, n))
        convol._banded_to_full_add(out, band, n, ks, 1.0)
        return out


class SharedDF(df.DFSolver):
    """Projected-seed, equal-order DHF with a common operator per kappa.

    A fixed complete spectrum preconditions updates only. Every residual uses
    the current Coulomb and nonlocal exchange field. No reuse across states.
    Limited to contiguous closed shells and a single innermost K/L2/L3 hole.
    """

    def __init__(self, z, target, mass, *, ns, corrections):
        self.groups = {}
        self.hole = None
        for i, s in enumerate(target):
            idx = self.groups.setdefault(s.kappa, [])
            if s.n != s.l + len(idx) + 1:
                raise ValueError("require contiguous ordered radial shells")
            idx.append(i)
            missing = 2 * abs(s.kappa) - s.occupation
            if missing:
                if (
                    self.hole is not None
                    or missing != 1
                    or (s.n, s.kappa) not in {(1, -1), (2, 1), (2, -2)}
                ):
                    raise ValueError("require a closed shell or one KL vacancy")
                self.hole = i
        self.q = np.array([s.occupation for s in target], float)
        if not target or self.q.sum() + int(self.hole is not None) != z:
            raise ValueError("expected neutral parent")
        super().__init__(
            z,
            target,
            ns=ns,
            ks=11,
            jj_configs=[JJConfig(target, 1.0)],
            exchange="hf",
            exchange_contraction="orbital",
            include_breit=corrections,
            include_qed=corrections,
            nuclear="fermi",
            nuclear_mass_number=mass,
            r_max=75.0,
            core_hole_stationary=True,
        )
        self._convol_cache = EqualGridCache(self.bsp_data)
        self._energy_h0_matrices = {
            k: da.build_dirac_matrices(ns, k, z, self.bsp_data, self._nuclear_potential)
            for k in self.groups
        }
        self.angular = {}
        for k in self.groups:
            weights = self.angular[k] = {}
            for i, s in enumerate(target):
                for r in cp.mbpt._allowed_k_range(k, s.kappa):
                    w = -exchange_lambda(k, s.kappa, r) / (4 * abs(k * s.kappa))
                    if w:
                        weights.setdefault(r, np.zeros(len(target)))[i] = w

    def _initial(self):
        if (
            not self.seed_orbitals
            or self.seed_orbitals.keys() != self.groups.keys()
            or self.kinetic_balance
        ):
            raise ValueError("require complete equal-order projected seed")
        x = np.zeros((2 * self.ns, len(self.q)))
        for k, idx in self.groups.items():
            for i, (p, q, n) in zip(idx, self.seed_orbitals[k], strict=True):
                if n != self.q[i] or any(
                    a.shape != (self.ns,) or a.dtype != float or a[0] or a[-2:].any()
                    for a in (p, q)
                ):
                    raise ValueError("invalid occupation, padding or basis")
                x[:, i] = np.concatenate((p, q))
            u = x[:, idx]
            if (
                not np.max(
                    abs(u.T @ self._energy_h0_matrices[k][1] @ u - np.eye(len(idx)))
                )
                < 1e-7
            ):
                raise ValueError("nonorthogonal seed")
        return x

    def _snapshot(self, x, *, dense):
        """Return F_eff or its action on every occupied column.

        Let D be the field of one spherical electron in h and g its capacity.
        Physical h-virtual coupling uses F_q - D/(g-1) by pair counting.
        Closed-virtual uses F_q. Closed-h rotations vary the missing electron
        in a full determinant and use F_q+D. A Hermitian rank-two update
        imposes all three blocks without duplicating the closed-shell field.
        """
        n, cache = self.ns, self._convol_cache
        p, q = x[:n].T.copy(), x[n:].T.copy()
        pp, qq = direct_field(p, q, self.q, cache)
        fields = {}
        y = np.empty_like(x)
        for k, idx in self.groups.items():
            a = self._energy_h0_matrices[k][0].copy()
            a[:n, :n] += pp
            a[n:, n:] += qq
            if dense:
                for r, v in self.angular[k].items():
                    weights = v * self.q
                    a[:n, :n] += cache.exchange_from_orbitals(r, "pppp", p, p, weights)
                    a[n:, n:] += cache.exchange_from_orbitals(r, "qqqq", q, q, weights)
                    cross = cache.exchange_from_orbitals(r, "qpqp", q, p, weights)
                    a[n:, :n] += cross
                    a[:n, n:] += cross.T
                fields[k] = a
            else:
                y[:, idx] = a @ x[:, idx]
        shells = [
            cp.se._Shell(p[i], q[i], s.kappa, 0.0) for i, s in enumerate(self.subshells)
        ]
        pairs = (
            ([(self.hole, self.hole)] if self.hole is not None else [])
            if dense
            else combinations_with_replacement(range(len(shells)), 2)
        )
        w = np.zeros(2 * n)
        for i, j in pairs:
            for r, weights in self.angular[shells[i].k].items():
                v = weights[j]
                if not v:
                    continue
                a = b = cache.transition(shells[i], shells[j], r)
                u = np.concatenate((a @ p[j], b @ q[j]))
                if i == j == self.hole:
                    w += (float(r == 0) + v) * u
                if not dense:
                    y[:, i] += v * self.q[j] * u
                    if j != i:
                        y[:, j] += v * self.q[i] * np.concatenate((a @ p[i], b @ q[i]))
        if self.hole is not None:
            k = shells[self.hole].k
            g = 2 * abs(k)
            s = self._energy_h0_matrices[k][1]
            idx = self.groups[k]
            h = x[:, self.hole]
            c = x[:, idx[1:]]
            v = s @ h
            d = (g * (s @ c) @ (c.T @ w) - w) / (g - 1)
            if dense:
                fields[k] += np.outer(d, v) + np.outer(v, d - (h @ d) * v)
            else:
                y[:, self.hole] += d
                y[:, idx[1:]] += np.outer(v, c.T @ d)
        return fields if dense else y

    def _spectrum(self, x):
        fields = self._snapshot(x, dense=True)
        keep, grid = da._get_keep_grid(self.ns, self.ns, self.ns, 1, 2)
        spec = {}
        for k, idx in self.groups.items():
            s = self._energy_h0_matrices[k][1]
            e, u = da._eigh_finite(fields[k][grid], s[grid])
            v = np.zeros((len(x), len(e)))
            v[keep] = u
            rows = np.flatnonzero(e > da.NEGATIVE_CONTINUUM_EDGE)[int(k > 0) :][
                : len(idx)
            ]
            overlap = np.abs(v[:, rows].T @ s @ x[:, idx])
            if (
                len(rows) != len(idx)
                or np.any(e[rows] >= 0)
                or np.min(overlap.diagonal()) < 0.9
            ):
                raise ArithmeticError("unbound or mismatched radial root")
            gaps = e[rows][None, :] - e[:, None]
            gaps[rows, np.arange(len(idx))] = np.inf
            if np.min(abs(gaps)) < 1e-12:
                raise ArithmeticError("degenerate radial root")
            spec[k] = (v, rows, 1 / gaps)
        return spec

    def _solve_scf(self, *, max_iter=160, tol=1e-10, orbital_tolerance=1e-8):
        if max_iter < 1 or not (0 < tol <= 1e-9 and 0 < orbital_tolerance <= 1e-8):
            raise ValueError("require strict convergence controls")
        self._calculation_controls = dict(
            max_iter=max_iter,
            tolerance=tol,
            orbital_tolerance=orbital_tolerance,
            exchange_contraction="orbital",
            mode="shared",
        )
        x = self._initial()
        spec = self._spectrum(x)
        history = []
        previous = None
        applied = np.inf
        for it in range(1, max_iter + 1):
            y = self._snapshot(x, dense=False)
            eps = (x * y).sum(axis=0)
            dx = np.empty_like(x)
            norms = []
            equation = []
            for k, idx in self.groups.items():
                s = self._energy_h0_matrices[k][1]
                v, rows, inverse = spec[k]
                sx = s @ x[:, idx]
                overlap = (v[:, rows].T @ sx).diagonal()
                if np.min(abs(overlap)) < 0.9:
                    raise ArithmeticError("lost radial identity")
                a = v.T @ (y[:, idx] - sx * eps[idx])
                # Remove the fixed reference mode, then impose tangency at x.
                z = v @ (a * inverse)
                dx[:, idx] = z - v[:, rows] * ((sx * z).sum(axis=0) / overlap)
                norms.extend(np.sqrt(np.sum((s @ dx[:, idx]) * dx[:, idx], axis=0)))
                equation.extend(
                    np.linalg.norm(a, axis=0) / np.maximum(1.0, np.abs(eps[idx]))
                )
            update = max(norms)
            change = np.max(abs(dx[: self.ns]), axis=0) / np.max(
                abs(x[: self.ns]), axis=0
            )
            residual = max(float(change.max()), float(update))
            if (
                it > 1
                and previous is not None
                and max(equation) <= tol
                and residual < tol
                and max(update, applied) <= orbital_tolerance
                and np.all(
                    abs(eps - previous) <= tol * 0.01 * np.maximum(1.0, abs(eps))
                )
            ):
                break
            previous = eps
            history = (history + [(x + dx, dx.ravel())])[-8:]
            trial = x + dx
            if len(history) > 1:
                basis = np.column_stack([v - dx.ravel() for _, v in history[:-1]])
                coeff = np.linalg.lstsq(basis, -dx.ravel(), rcond=None)[0]
                for (u, _), a in zip(history[:-1], coeff, strict=True):
                    trial += a * (u - (x + dx))
            applied = 0.0
            for k, idx in self.groups.items():
                s = self._energy_h0_matrices[k][1]
                u = trial[:, idx]
                trial[:, idx] = np.linalg.solve(np.linalg.cholesky(u.T @ s @ u), u.T).T
                a = trial[:, idx] - x[:, idx]
                applied = max(
                    applied, float(np.sqrt(np.max((a * (s @ a)).sum(axis=0))))
                )
            x = trial
        else:
            raise ArithmeticError(f"unresolved DF residual {residual}")
        if np.any(eps >= 0):
            raise ArithmeticError("unbound radial root")
        orbitals = {
            k: [
                (
                    x[: self.ns, i].copy(),
                    x[self.ns :, i].copy(),
                    self.subshells[i].occupation,
                )
                for i in idx
            ]
            for k, idx in self.groups.items()
        }
        energies = {s.label: float(eps[i]) for i, s in enumerate(self.subshells)}
        total, parts = self._final_energy_checked(orbitals, energies)
        parts["max_same_kappa_overlap"] = df._max_same_kappa_overlap(
            orbitals, self.bsp_data
        )
        diag = dict(
            orbital_update_tolerance=orbital_tolerance,
            undamped_orbital_update_norm=float(update),
            applied_orbital_update_norm=applied,
            orbital_update_metric="Dirac overlap matrix",
            _core_hole_rotation_mode="local_stationary_v1",
            _nuclear_profile=self.nuclear_profile,
            _diis_residual_policy="shared_spectral_v1",
            factorizations=len(spec),
            relative_equation_residual=float(max(equation)),
        )
        return self._finalize_with_corrections(
            df.SCFResult(
                converged=parts["max_same_kappa_overlap"] < 1e-7,
                iterations=it,
                residual=residual,
                total_energy=total,
                orbital_energies=energies,
                subshells=self.subshells,
                energy_components=parts,
                orbitals_raw=df._canonicalized_orbitals_raw(orbitals),
                Z=self.Z,
                _bsp_data=self.bsp_data,
                solver_diagnostics=diag,
            )
        )
