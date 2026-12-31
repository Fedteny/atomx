"""Resolved diagram K-alpha lines of closed-shell parents in the isolated atom.

The initial and final one-hole states are optimized independently. Photon
energies are differences of total energies. Relative E1 rates use the
initial-state radial field (no spectator overlap or shake satellites).
"""

from dataclasses import replace
from math import isfinite

from atomx.config.jj_coupling import JJConfig, generate_jj_average
from atomx.constants import HARTREE_EV
from atomx.methods.dirac_fock import DiracFock
from atomx.properties.transitions.fluorescence import fluorescence_rates
from atomx.types import NuclearModel

_HOLES = {"K": (1, -1), "L2": (2, 1), "L3": (2, -2)}


def _parent(z, config):
    shells, states = generate_jj_average(config)
    keys = {(s.n, s.kappa) for s in shells}
    if (
        len(states) != 1
        or len(keys) != len(shells)
        or sum(s.occupation for s in shells) != z
        or any(s.occupation != s.j2 + 1 for s in shells)
        or not keys.issuperset(_HOLES.values())
    ):
        raise ValueError("require a neutral closed shell with filled 1s and 2p")
    return shells


def _state(z, parent, hole, method, ns):
    shells = [
        replace(s, occupation=s.occupation - int((s.n, s.kappa) == _HOLES[hole]))
        for s in parent
    ]
    expected = {s.label: s.occupation for s in shells}
    result = method.solve(
        z,
        shells,
        jj_configs=[JJConfig(shells, 1.0)],
        ns=ns,
        use_physics_grid=False,
        r_max=75.0,
        tol=1e-9,
        orbital_tolerance=1e-8,
        max_iter=160,
    )
    if result._bsp_data["ns"] != ns:
        raise ArithmeticError("requested radial dimension was overridden")
    diag = result.solver_diagnostics
    app = result.correction_application
    ec = result.energy_components
    if (
        not result.converged
        or not 0 <= result.residual <= 1e-9
        or not 0 <= diag["undamped_orbital_update_norm"] <= 1e-8
        or not 0 <= ec["max_same_kappa_overlap"] <= 1e-7
        or {s.label: s.occupation for s in result.subshells} != expected
        or diag["_core_hole_rotation_mode"] != "local_stationary_v1"
        or diag["_nuclear_profile"]["model"] != "fermi"
        or diag["se_method"] != "mohr"
        or app.skipped
        or app.stage != "post_scf"
        or diag["_breit_provenance"]["mode"] != "dbsr_hf"
    ):
        raise ArithmeticError(
            f"Z={z} {hole} ns={ns}: failed vacancy or SCF checks, "
            f"iterations={result.iterations}, residual={result.residual}, "
            f"update={diag['undamped_orbital_update_norm']}"
        )
    terms = dict(DF=app.base_energy, Breit=ec["E_Breit"], SE=ec["E_SE"], VP=ec["E_VP"])
    if not abs(sum(terms.values()) - result.total_energy) < 1e-9:
        raise ArithmeticError("inconsistent correction ledger")
    report = dict(
        occupation=expected,
        nucleus=diag["_nuclear_profile"],
        energy_Ha=result.total_energy,
        terms_Ha=terms,
        residual=result.residual,
        iterations=result.iterations,
        update=diag["undamped_orbital_update_norm"],
        max_same_kappa_overlap=ec["max_same_kappa_overlap"],
    )
    return result, report


def _line(initial, final):
    if initial["nucleus"] != final["nucleus"]:
        raise ValueError("inconsistent nuclear fields")
    photon = (initial["energy_Ha"] - final["energy_Ha"]) * HARTREE_EV
    terms = {
        key: (value - final["terms_Ha"][key]) * HARTREE_EV
        for key, value in initial["terms_Ha"].items()
    }
    if not (photon > 0 and abs(sum(terms.values()) - photon) < 1e-8):
        raise ArithmeticError("inconsistent photon energy")
    return dict(photon_eV=photon, terms_eV=terms)


def k_alpha_doublet(Z, config, *, mass_number, ns=120):
    """Solve 1s and both 2p vacancies for a neutral closed configuration.

    Scope: 10 <= Z <= 36, nonrelativistic configuration string, finite
    Fermi charge distribution, no recoil. Order 11 B-splines on the
    fixed-size grid to 75 bohr. Static configuration-average Breit, Mohr
    self energy and Uehling shifts are evaluated after DF. Each of these
    jj configurations has only a single open vacancy. KL2 is K-alpha2
    and KL3 is K-alpha1. The reported KL3 branching fraction is conditional
    on these two lines only. It is not a fluorescence yield.
    """
    if type(Z) is not int or not 10 <= Z <= 36:
        raise ValueError("require integer 10 <= Z <= 36")
    if type(mass_number) is not int or mass_number < Z:
        raise ValueError("invalid mass number")
    if type(ns) is not int or ns <= 11:
        raise ValueError("require integer basis size above order 11")
    parent = _parent(Z, config)
    method = DiracFock(
        nuclear=NuclearModel.FERMI,
        nuclear_mass_number=mass_number,
        basis_order=11,
        breit=True,
        qed=True,
        core_hole_stationary=True,
    )
    initial, k = _state(Z, parent, "K", method, ns)
    states = {"K": k}
    lines = {}
    for hole, label in (("L2", "2p1/2"), ("L3", "2p3/2")):
        _, final = _state(Z, parent, hole, method, ns)
        states[hole] = final
        line = _line(k, final)
        # The public rate operator takes n,l energies. Select only the
        # requested j contribution from each call, never the shell total.
        rates = fluorescence_rates(
            initial, (1, 0), photon_energies_eV={(2, 1): line["photon_eV"]}
        )
        (rate,) = [
            a["per_vacancy_per_s"] for a in rates["lines"] if a["source"] == label
        ]
        if not isfinite(rate) or rate <= 0:
            raise ArithmeticError("invalid K-alpha rate")
        lines["K" + hole] = dict(line, rate_per_s=rate)
    return dict(
        Z=Z,
        config=config,
        charge=1,
        ns=ns,
        mass_number=mass_number,
        states=states,
        lines=lines,
        splitting_eV=lines["KL3"]["photon_eV"] - lines["KL2"]["photon_eV"],
        kl3_fraction=lines["KL3"]["rate_per_s"]
        / sum(line["rate_per_s"] for line in lines.values()),
    )
