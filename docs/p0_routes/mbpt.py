"""Full closed-shell MBPT(2) from a fixed converged Ne reference."""
import numpy as np

RTOL = 1e-11
ATOL = 1e-13


def prepare(arm):
    from atomx.methods.dirac_fock import DFSolver, neon_subshells
    from atomx.methods.mbpt import mbpt2_energy

    if arm not in ("A", "B"):
        raise ValueError(arm)
    core = DFSolver(Z=10, subshells=neon_subshells(), ns=80, ks=7,
                    exchange="hf", kinetic_balance=True).solve(tol=1e-8, max_iter=100)
    if not core.converged:
        raise RuntimeError("Ne reference did not converge")

    def call():
        return mbpt2_energy(core, kappa_max=4)

    def extract(result):
        return {
            "id_pairs": np.asarray(list(result.pair_contributions)),
            "id_counts": np.asarray(list(result.n_virtuals.items())),
            "hf_Ha": core.total_energy,
            "pair_Ha": np.asarray(list(result.pair_contributions.values())),
            "total_Ha": result.correlation_energy,
        }

    return call, extract


def prepare_matrix(arm):
    """Separate signed 2p1h and 2h1p attachment control, excluded from Ne timing."""
    from atomx.methods.dirac_fock import DFSolver, neon_subshells
    from atomx.methods.mbpt import build_virtual_basis
    from atomx.methods.mbpt_matrix import build_mbpt2_matrix_self_energy

    if arm not in ("A", "B"):
        raise ValueError(arm)
    core = DFSolver(Z=11, subshells=neon_subshells(), ns=60, ks=7,
                    exchange="hf", kinetic_balance=True).solve(tol=1e-8, max_iter=100)
    if not core.converged:
        raise RuntimeError("Na+ reference did not converge")
    _, states = build_virtual_basis(core, -1, e_max=50., orthogonal_to_occupied=True)
    targets = [(p, q, -1, e) for p, q, e in states[:2]]
    energy = states[0][2] + .071

    def call():
        return build_mbpt2_matrix_self_energy(
            core, targets, reference_identity="Na:VN", virtual_kappas=(-1, 1, -2, 2, -3),
            n_virt_max=8,
        )

    def extract(model):
        return {
            "id_poles": model.poles_Ha,
            "residues": model.residues_Ha2,
            "sigma": model.evaluate(energy),
            "derivative": model.derivative(energy),
        }

    return call, extract
