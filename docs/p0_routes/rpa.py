"""Ne closed-shell TDHF benchmark, using the live G4 continuum space."""

import numpy as np

RTOL = 1e-10
ATOL = 1e-10


def prepare(arm):
    """Build the same canonical reference in each source checkout."""
    from atomx.methods.dirac_fock import DFSolver, Subshell
    from atomx.methods.rpa import (
        dense_continuum_virtuals,
        dipole_polarizability,
        reduced_dipole,
        solve_rpa,
        trk_sum,
    )

    occupied = [(1, -1), (2, -1), (2, 1), (2, -2)]
    subshells = [Subshell(n, k, 2.0 * abs(k)) for n, k in occupied]
    df = DFSolver(Z=10, subshells=subshells, ns=40, ks=7, starting_potential="tfda")
    result = df.solve()
    if not result.converged:
        raise RuntimeError("Ne DF failed to converge")
    orbitals = {key: (P, Q) for key, (P, Q, _) in result.orbitals_by_subshell().items()}
    eps = {(s.n, s.kappa): result.orbital_energies[s.label] for s in subshells}
    virtuals, energies = dense_continuum_virtuals(result)
    orbitals.update(virtuals)
    eps.update(energies)
    particles = list(virtuals)

    def call():
        block = solve_rpa(orbitals, df.bsp_data, eps, occupied, particles, 2, -1)
        trk = trk_sum(block, orbitals, df.bsp_data, eps)
        alpha = dipole_polarizability(block, orbitals, df.bsp_data)
        return block, trk, alpha

    def extract(output):
        block, trk, alpha = output
        x, y, w = block.X, block.Y, block.omega_au
        a, b = block.A, block.B
        np.testing.assert_allclose(a, a.T, atol=1e-12, rtol=0)
        np.testing.assert_allclose(b, b.T, atol=1e-12, rtol=0)
        np.testing.assert_allclose(a @ x + b @ y, x * w, atol=ATOL, rtol=RTOL)
        np.testing.assert_allclose(-b @ x - a @ y, y * w, atol=ATOL, rtol=RTOL)
        np.testing.assert_allclose((x**2 - y**2).sum(axis=0), 1, atol=ATOL, rtol=0)
        if not (len(particles) > 40 and trk > 8 and abs(alpha - 2.374467681) <= 0.005):
            raise AssertionError("Ne G4 completeness or response failed")
        # A weighted sum of full mode outer products preserves the relative
        # X/Y phases, but is invariant under signs and degenerate rotations.
        modes = np.vstack((x, y))
        d = np.array(
            [reduced_dipole(orbitals, df.bsp_data, p, h) for p, h in block.ph_pairs]
        )
        strengths = (2 / 3) * w * ((x + y).T @ d) ** 2
        np.testing.assert_allclose(
            np.sum(strengths / w**2), alpha, atol=ATOL, rtol=RTOL
        )
        # Compare total strength within each degenerate manifold.
        starts = np.r_[0, np.flatnonzero(np.diff(w) > ATOL) + 1]
        return {
            "id_manifold_starts": starts,
            "e1_strength": np.add.reduceat(strengths, starts),
            "id_ph": np.asarray(block.ph_pairs),
            "orbital_energies": np.asarray([eps[key] for key in occupied + particles]),
            "A": a,
            "B": b,
            "omega_au": w,
            "mode_sum": (modes / (1 + w)) @ modes.T,
            "trk_df": trk,
            "alpha_au": alpha,
        }

    return call, extract
