"""Specialized occupied-block rotations for a single inner vacancy.

Full DBSR orbital equations and convergence gates are inherited from
DFSolver. Only the post-sweep occupied-space steps are specialized.
"""

import numpy as np

from atomx.angular.coefficients import exchange_lambda
from atomx.config.jj_coupling import JJConfig
from atomx.methods.dirac_fock import DFSolver
from atomx.methods.mbpt import _allowed_k_range
from atomx.numerics.bspline import shell_exchange as sx
from atomx.numerics.bspline.exchange_reuse import SnapshotExchangeCache


class VacancyDF(DFSolver):
    """One KL diagram vacancy in an otherwise closed parent, atomic units.

    Fixed Fermi nucleus, equal-order splines, no frozen configurations.
    The only open subshell must be the innermost of its kappa. Static
    Breit and QED, when requested, remain post-SCF corrections.
    """

    def __init__(self, z, target, mass, *, ns=120, ks=11, corrections=True):
        vacancies = [s for s in target if s.occupation != 2 * abs(s.kappa)]
        if (
            len(vacancies) != 1
            or sum(s.occupation for s in target) != z - 1
            or (vacancies[0].n, vacancies[0].kappa) not in {(1, -1), (2, 1), (2, -2)}
            or vacancies[0].occupation != 2 * abs(vacancies[0].kappa) - 1
            or len({(s.n, s.kappa) for s in target}) != len(target)
        ):
            raise ValueError("requires a single K or 2p vacancy")
        if any(s.occupation <= 0 for s in target):
            raise ValueError("all shells must be occupied")
        self.groups = {}
        for i, s in enumerate(target):
            group = self.groups.setdefault(s.kappa, [])
            if group and s.n <= target[group[-1]].n:
                raise ValueError("unordered shells")
            group.append(i)
        self.hole_kappa = vacancies[0].kappa
        self.capacity = np.array([2 * abs(s.kappa) for s in target], dtype=float)
        self.charges = np.array([s.occupation for s in target], dtype=float)
        self.angular = {}
        for k in self.groups:
            weights = {}
            for i, s in enumerate(target):
                for rank in _allowed_k_range(k, s.kappa):
                    v = -exchange_lambda(k, s.kappa, rank) / (
                        2 * abs(k) * self.capacity[i]
                    )
                    if v:
                        weights.setdefault(rank, np.zeros(len(target)))[i] = v
            self.angular[k] = weights
        super().__init__(
            z,
            target,
            ns=ns,
            ks=ks,
            jj_configs=[JJConfig(target, 1.0)],
            exchange="hf",
            exchange_contraction="orbital",
            include_breit=corrections,
            include_qed=corrections,
            nuclear="fermi",
            nuclear_mass_number=mass,
            r_max=75.0,
            core_hole_stationary=True,
            starting_potential="tfda" if z >= 20 else None,
        )
        self._convol_cache = SnapshotExchangeCache(self.bsp_data)

    def _snapshot(self, orbitals, occupations):
        rows = self._flatten_orbitals(orbitals)
        if len(rows) != len(self.subshells) or any(
            v[2] != s.occupation or v[3] != s.kappa
            for v, s in zip(rows, self.subshells, strict=True)
        ):
            raise ValueError("changed radial occupation")
        p, q = (np.stack([s[j] for s in rows]) for j in (0, 1))
        direct = sx.direct_field(p, q, occupations, self._convol_cache)

        def project(k, idx):
            exchange = {r: v * occupations for r, v in self.angular[k].items()}
            return sx.projected_field(
                self._energy_h0_matrices[k][0],
                p,
                q,
                direct,
                exchange,
                idx,
                self._convol_cache,
            )

        return project

    def _canonicalize_closed_subshells(self, orbitals, orbital_energies, kappa_groups):
        # The conventional field agrees with each DBSR target field
        # when it acts on that full shell. The closed projector is
        # unchanged by any of the following gauge rotations.
        field = self._snapshot(orbitals, self.charges)
        n = self.bsp_data["ns"]
        for k, group in self.groups.items():
            start = int(k == self.hole_kappa)
            indices = group[start:]
            if len(indices) < 2:
                continue
            eps, rotation = np.linalg.eigh(field(k, indices))
            shells = orbitals[k]
            c = (
                np.column_stack([np.concatenate(entry[:2]) for entry in shells[start:]])
                @ rotation
            )
            for j, i in enumerate(indices):
                shells[start + j] = (
                    c[:n, j].copy(),
                    c[n:, j].copy(),
                    shells[start + j][2],
                )
                orbital_energies[self.subshells[i].label] = float(eps[j])

    def _optimize_same_kappa_rotations(self, orbitals, *, core_hole_stationary=True):
        # For one vacancy E = E_full - <h|F_full|h>. The full
        # determinant and field are invariant to these rotations.
        k = self.hole_kappa
        group = self.groups[k]
        if len(group) < 2 or not core_hole_stationary:
            return 0.0
        h = self._snapshot(orbitals, self.capacity)(k, group)
        shells = orbitals[k]
        maximum = 0.0
        for i in range(1, len(group)):
            # vi'=c vi+s v0, v0'=c v0-s vi. Solve for the nearest
            # stationary point including negative curvature, not a minimum.
            angle = 0.5 * np.arctan2(2 * h[i, 0], h[i, i] - h[0, 0])
            if angle > np.pi / 4:
                angle -= np.pi / 2
            elif angle < -np.pi / 4:
                angle += np.pi / 2
            angle = float(np.clip(angle, -0.1, 0.1))
            c, s = np.cos(angle), np.sin(angle)
            pi, qi, ni = shells[i]
            pj, qj, nj = shells[0]
            shells[i] = (c * pi + s * pj, c * qi + s * qj, ni)
            shells[0] = (c * pj - s * pi, c * qj - s * qi, nj)
            rot = np.array([[c, -s], [s, c]])
            h[:, [i, 0]] = h[:, [i, 0]] @ rot
            h[[i, 0], :] = rot.T @ h[[i, 0], :]
            maximum = max(maximum, abs(angle))
        return maximum
