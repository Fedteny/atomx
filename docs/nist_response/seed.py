"""Fresh coarse-to-fine initialization of full reference-grid DF solves."""

from dataclasses import replace
from time import perf_counter

from atomx.config.jj_coupling import JJConfig
from atomx.methods.dirac_fock import DFSolver
from atomx.numerics.bspline.exchange_reuse import SnapshotExchangeCache
from atomx.numerics.bspline.radial_seed import project_guess
from atomx.properties.transitions import k_emission as ke
from docs.nist_spin import breit
from docs.non_xas import xes


def setup(name, leg, ns, correct):
    z, m, c = xes.PANEL[name]
    shells = ke._parent(z, c)
    if leg != "neutral":
        shells = [
            replace(s, occupation=s.occupation - int((s.n, s.kappa) == ke._HOLES[leg]))
            for s in shells
        ]
    s = DFSolver(
        z,
        shells,
        ns=ns,
        ks=11,
        jj_configs=[JJConfig(shells, 1.0)],
        exchange="hf",
        exchange_contraction="orbital",
        include_breit=correct,
        include_qed=correct,
        nuclear="fermi",
        nuclear_mass_number=m,
        r_max=75.0,
        core_hole_stationary=True,
        starting_potential="tfda" if z >= 20 else None,
    )
    s._convol_cache = SnapshotExchangeCache(s.bsp_data)
    return s


def solve(name, leg, coarse=80):
    start = perf_counter()
    info = {}
    full = setup(name, leg, 200 if leg == "neutral" else 120, leg != "neutral")
    if coarse:
        small = setup(name, leg, coarse, False)
        r = small.solve(tol=1e-9, orbital_tolerance=1e-8, max_iter=160)
        full.seed_orbitals = project_guess(r, full.bsp_data)
        info.update(
            seed_ns=coarse, seed_iterations=r.iterations, seed_s=perf_counter() - start
        )
        small._convol_cache.release_shared_banks()
    r = full.solve(tol=1e-9, orbital_tolerance=1e-8, max_iter=160)
    d = r.solver_diagnostics
    if not (
        r.converged
        and 0 <= r.residual <= 1e-9
        and 0 <= d["undamped_orbital_update_norm"] <= 1e-8
        and 0 <= r.energy_components["max_same_kappa_overlap"] <= 1e-7
        and d["_nuclear_profile"]["requested_mass_number"] == xes.PANEL[name][1]
        and d["_nuclear_profile"]["model"] == "fermi"
    ):
        raise ArithmeticError("unresolved reference")
    info.update(
        elapsed_s=perf_counter() - start,
        iterations=r.iterations,
        residual=r.residual,
        update=d["undamped_orbital_update_norm"],
        max_overlap=r.energy_components["max_same_kappa_overlap"],
        spinor_sha256=breit.spinor_hash(r.orbitals_by_subshell()),
    )
    return r, info
