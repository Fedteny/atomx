"""Full carbon CAS(4,16 spinors) spectrum in a common 1s² Dirac–Fock field."""

import numpy as np

# Absolute gates on every scalar in H (Ha), E (Ha), residuals, Gram and
# signed vectors after fixing one global sign per non-degenerate state.
RTOL = 0.0
ATOL = 1e-10


def carbon_comparison(result):
    """Fixed even-sector order from ASD 5.12, levels/asd.006000, lines 191–197.

    Return signed residuals (cm⁻¹), configuration weights, and the strict
    majority mask. Keep rejected ranks for diagnosis without reassigning.
    """
    from atomx.constants import HARTREE_CM1

    even = {b.sector[0]: b for b in result.blocks if b.sector[1] == 1}
    levels, weights = [], []
    for j2, row in ((0, 0), (2, 0), (4, 0), (4, 1), (0, 1)):
        block = even[j2]
        weight = 0.0
        for index, c in zip(block.indices, block.coefficients[:, row], strict=True):
            shells = result.csf_identities[index][0]
            occupied_s = [(n, k, q) for n, k, q in shells if k == -1]
            count_2p = sum(q for n, k, q in shells if n == 2 and k in (1, -2))
            if occupied_s == [(1, -1, 2), (2, -1, 2)] and count_2p == 2:
                weight += c * c
        weights.append(weight)
        levels.append(block.energies_Ha[row])
    residuals = (np.array(levels) - levels[0]) * HARTREE_CM1 - np.array(
        [0., 16.4167130, 43.4134567, 10192.657, 21648.030]
    )
    return residuals, np.asarray(weights), np.asarray(weights) > 0.5


def prepare(arm, *, Z=6):
    from atomx.config.csf import CSF, enumerate_jj_orbital_space
    from atomx.constants import HARTREE_CM1
    from atomx.methods.ci_blocks import plan_ci_blocks, solve_ci_blocks
    from atomx.methods.dirac_fock import DFSolver, Subshell
    from atomx.methods.mbpt import build_virtual_basis

    engine = {"A": "streamed", "B": "batched"}[arm]
    ns = 50
    cap = {6: 1820, 8: 8008}[Z]
    core = DFSolver(Z=Z, subshells=[Subshell(1, -1, 2)], ns=ns, ks=9).solve()
    if not core.converged:
        raise RuntimeError("1s² Dirac–Fock reference did not converge")
    orbitals = {k: pair[:2] for k, pair in core.orbitals_by_subshell().items()}
    active = []
    for kappa in (-1, 1, -2):
        _, band = build_virtual_basis(
            core, kappa, e_max=50.0, potential_mode="VN", orthogonal_to_occupied=True
        )
        for i, n in enumerate((2, 3)):
            active.append((n, kappa))
            orbitals[n, kappa] = tuple(band[i][:2])
    space = enumerate_jj_orbital_space(active, Z - 2, magnetic_state_cap=cap)
    csfs = tuple(
        CSF(
            [Subshell(1, -1, 2), *c.subshells],
            total_J2=c.total_J2,
            parity=c.parity,
            coupling=((0, 0, 0), *c.coupling),
        )
        for c in space
    )
    plan = plan_ci_blocks(csfs)
    if plan["estimated_peak_bytes"] > 2 * 1024**3:
        raise MemoryError("CI plan exceeds 2 GiB")

    def call():
        return solve_ci_blocks(
            csfs,
            orbitals,
            core._bsp_data,
            Z,
            ns,
            nuclear_potential=core._nuclear_potential,
            memory_bytes=2 * 1024**3,
            engine=engine,
        )

    def extract(result):
        out = {"id_csfs": np.frombuffer(repr(result.csf_identities).encode(), np.uint8)}
        out["id_basis"] = np.frombuffer(repr(result.radial_binding).encode(), np.uint8)
        if Z == 6:
            errors, weights, accepted = carbon_comparison(result)
            out["nist_rank_residuals_Ha"] = errors / HARTREE_CM1
            out["nist_configuration_weights"] = weights
            out["id_nist_accepted"] = accepted.astype(np.uint8)
        for i, block in enumerate(result.blocks):
            out[f"id_sector{i}"] = np.array(block.sector)
            out[f"id_indices{i}"] = block.indices
            out[f"H{i}"] = block.hamiltonian_Ha
            out[f"E{i}"] = block.energies_Ha
            if np.any(np.diff(block.energies_Ha) < 1e-9):
                raise ValueError("Unresolved same-sector roots require projector comparison")
            coeff = block.coefficients
            pivots = np.argmax(np.abs(coeff), axis=0)
            out[f"C{i}"] = coeff * np.sign(coeff[pivots, np.arange(len(pivots))])
            out[f"residual{i}"] = block.residual_Ha
            out[f"gram{i}"] = block.gram_defect
        return out

    return call, extract
