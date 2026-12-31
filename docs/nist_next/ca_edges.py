"""Ca vapor thresholds and a separate configuration-interaction diagnostic."""

from pathlib import Path

import numpy as np

from atomx.methods import mbpt
from docs.nist_next.ca import (
    EV,
    HOLES,
    MAIN,
    SHELL_D,
    VALENCE,
    breit,
    compare,
    complete,
    kl,
    photon,
    reorganize,
    xes,
)
from docs.nist_spin import qed

EDGE = {"K": (4050.48, 0.30, 4049.35, "17v"), "L3": (356.28, 0.50, 358.37, "22v")}


def edge_reference():
    # Raw TSV fingerprint from the previous import, independently checked.
    r = compare.read(breit.TABLE)["Ca"]
    if (
        r["sha256"]
        != "ab68f8989493dd7fdabd6dcd6dbb5973a0ae9e6672dcbed7b5eecaa29c824c2e"
    ):
        raise ValueError("Ca references changed")
    energies = {
        h: dict(vapor_eV=v, unc_eV=u, theory_eV=t, ref=ref)
        for h, (v, u, t, ref) in EDGE.items()
    }
    return dict(url=r["url"], sha256=r["sha256"], edges=energies)


def absolute_terms(r, df):
    """Construct matched atom and vacancy ledgers without repeated corrections."""
    from atomx.corrections.qed import compute_vp_energy
    from atomx.properties.transitions import kl_corrections as rad
    from atomx.radial_state import native_radial_state

    z = r.Z
    profile = r.solver_diagnostics["_nuclear_profile"]
    m = profile["requested_mass_number"] * breit.U_ME
    shells = r.subshells
    native = native_radial_state(r)
    occ = list(native.occupied)
    work = native.correction_workspace()
    # The public KL-only wrapper excludes the closed neutral by design.
    # Reuse the same underlying validated orbital operator for all states.
    shifts = rad._terms(z, profile, shells, occ, work)
    if sum(s.occupation for s in shells) == z - 1 and rad.radiative_terms(r) != shifts:
        raise ValueError("KL radiative operator mismatch")
    waves = {key: item[:2] for key, item in r.orbitals_by_subshell().items()}
    eps = {(s.n, s.kappa): r.orbital_energies[s.label] for s in shells}
    ws = r._bsp_data
    cfg = [kl.JJConfig(shells, 1.0)]
    magnetic = breit.breit_ci.breit_configuration_average(
        waves, ws, z, ws["ns"], cfg, orbital_energies=eps
    )
    orbitals = [(*waves[s.n, s.kappa], s.occupation, s.kappa, s.label) for s in shells]
    momentum = breit.recoil.recoil_radial_matrix(
        [(*x[:2], x[3]) for x in orbitals], ws, z
    )
    nms = sum(s.occupation * momentum[i, i] for i, s in enumerate(shells)) / m
    sms = (
        breit.specific_recoil.configuration_average_recoil(
            orbitals, ws, Z=z, jj_configs=cfg
        )
        / m
    )
    return dict(
        DF=df,
        finite_Breit=magnetic,
        SE=shifts["se_Ha"]["shabaev"],
        VP=compute_vp_energy(occ, work, z),
        WK=shifts["wk_Ha"],
        nms=nms,
        sms=sms,
    )


def active_ci(r, hole, df, cache):
    """Fixed-hole valence CI. Both 2p j partners included at the target J."""
    from types import SimpleNamespace

    from atomx.config.csf import enumerate_jj_csfs
    from atomx.physics.csf import matrix

    core = [s for s in r.subshells if s.label != VALENCE["Ca"]]
    if sum(s.occupation for s in core) != 17 or any(s.kappa in SHELL_D for s in core):
        raise ValueError("expected 17 frozen core electrons without d shells")
    ws = r._bsp_data
    density = SimpleNamespace(
        _bsp_data=ws,
        Z=r.Z,
        subshells=core,
        orbitals_raw=r.orbitals_raw,
        _nuclear_potential=r._nuclear_potential,
    )
    fields = mbpt._build_closed_shell_focks(
        density, SHELL_D, cache=cache, potential_mode="VN", factored_exchange=True
    )
    roots = {}
    waves = {key: item[:2] for key, item in r.orbitals_by_subshell().items()}
    for k, (h, s) in fields.items():
        _, v = mbpt._virtual_basis_from_fock(r, k, h, s, None, True)
        roots[str(k)] = [e for p, q, e in v[:3]]
        for n, (p, q, _e) in enumerate(v[:3], 3):
            waves[n, k] = p, q
    prefix = breit.breit_ci.configuration_string_of(core)
    target = breit.HOLES[hole]
    csfs = [breit.csf_for(r.subshells, hole)]
    sizes = []
    for n in (3, 4, 5):
        additions = [f"4s1 {n}d1", f"{n}d2"] + [f"{j}d1 {n}d1" for j in range(3, n)]
        for add in additions:
            csfs.extend(
                c
                for c in enumerate_jj_csfs(prefix + " " + add)
                if (c.total_J2, c.parity) == target
            )
        sizes.append(len(csfs))
    h = matrix.build_ci_matrix(
        csfs,
        waves,
        None,
        ws,
        r.Z,
        ws["ns"],
        nuclear_potential=r._nuclear_potential,
        convol_cache=cache,
    )
    error = abs(h[0, 0] - df)
    if not error <= 1e-8 or not np.max(abs(h - h.T)) < 1e-10:
        raise ArithmeticError(f"CI diagonal or symmetry error {error}")
    matrix._reset_memo()
    blocks = []
    for n in sizes:
        sub = h[:n, :n] - h[0, 0] * np.eye(n)
        e, v = np.linalg.eigh(sub)
        weight = v[0] ** 2
        residual = np.max(np.linalg.norm(sub @ v - v * e, axis=0))
        if residual >= 1e-8 or abs(weight.sum() - 1) > 1e-10 or abs(weight @ e) > 1e-9:
            raise ArithmeticError("invalid valence CI eigensystem")
        i = int(np.argmax(weight))
        blocks.append(
            dict(
                dimension=n,
                shift_eV=e[i] * EV,
                weight=weight[i],
                root=i,
                lowest_eV=e[0] * EV,
                residual_Ha=residual,
                levels_eV=(e * EV).tolist(),
                strength=weight.tolist(),
            )
        )
    return dict(
        reference_error_Ha=error,
        J2=target[0],
        parity=target[1],
        roots_Ha=roots,
        blocks=blocks,
    )


def edge_score(data, terms, values):
    records = {}
    control = compare.read(compare.old.HERE / "qed.json")["cases"]["Ca"]["160"]
    mag = compare.read(compare.old.HERE / "breit.json")["cases"]["Ca"]["160"]["states"]
    for key, (ns, _l) in complete.SPACES.items():
        states = data["cases"]["Ca"][str(ns)]["parent"]
        g = states["neutral"]["absolute_Ha"]
        records[key] = {}
        for hole in HOLES:
            a = states[hole]["absolute_Ha"]
            if ns == 160:
                b = mag[hole]
                q = control[hole]
                ref = dict(
                    DF=b["terms_Ha"]["DF"],
                    finite_Breit=b["finite_Ha"],
                    SE=q["se_Ha"]["shabaev"],
                    VP=b["terms_Ha"]["VP"],
                    WK=q["wk_Ha"],
                    nms=b["delta_Ha"]["nms"],
                    sms=b["delta_Ha"]["sms"],
                )
                for field, x in ref.items():
                    if abs(x - a[field]) > 1e-9:
                        raise ValueError("changed absolute energy term")
            poles = kl.se.Pole(**terms["Ca"][key]["terms_Ha"][hole])
            shifts = reorganize(states, key)["holes_eV"][hole]
            base = {term: (a[term] - g[term]) * EV for term in g}
            frozen = sum(base.values()) - EV * poles.beyond_spherical
            relaxed = frozen + shifts["reorganization"]["all"]
            rec = dict(base_terms_eV=base, frozen_eV=frozen, relaxed_eV=relaxed)
            if hole in EDGE:
                v, u, t, ref = EDGE[hole]
                rec.update(
                    frozen_error_eV=frozen - v,
                    relaxed_error_eV=relaxed - v,
                    theory_error_eV=t - v,
                    within_unc=bool(abs(relaxed - v) <= u),
                )
            records[key][hole] = rec
        photon_values = photon(
            {hole: v["relaxed_eV"] for hole, v in records[key].items()}
        )
        if any(abs(photon_values[k] - values[key]["Ca"][k]) > 1e-3 for k in xes.LINES):
            raise ValueError("absolute energy difference changed the line")
    change = max(
        abs(records[key][h]["relaxed_eV"] - records[MAIN][h]["relaxed_eV"])
        for key in records
        if key != MAIN
        for h in HOLES
    )
    return dict(
        reference=edge_reference(),
        predictions=records,
        max_change_eV=change,
        numerical_pass=bool(change < 0.01),
    )


def sources():
    paths = [
        Path(__file__).resolve(),
        xes.ROOT / "src/atomx/corrections/qed.py",
        xes.ROOT / "src/atomx/physics/csf/matrix.py",
        xes.ROOT / "src/atomx/config/csf.py",
        xes.ROOT / "src/atomx/angular/csf_hamiltonian.py",
    ]
    return qed.sources() | {str(p.relative_to(xes.ROOT)): xes.digest(p) for p in paths}


def score(data, terms, values):
    out = edge_score(data, terms, values)
    ci = {}
    for n in ("160", "200"):
        results = data["cases"]["Ca"][n]["parent"]
        blocks = []
        for i in range(3):
            v = {h: results[h]["ci"]["blocks"][i] for h in HOLES}
            shift = photon({h: v[h]["shift_eV"] for h in HOLES})
            for b in v.values():
                if not (
                    b["root"] == int(np.argmax(b["strength"]))
                    and b["weight"] == b["strength"][b["root"]]
                    and b["shift_eV"] == b["levels_eV"][b["root"]]
                    and b["residual_Ha"] < 1e-8
                ):
                    raise ValueError("changed CI root")
            blocks.append(
                dict(
                    photon_delta_eV=shift,
                    identity_pass=bool(min(z["weight"] for z in v.values()) >= 0.50),
                )
            )
        ci[n] = blocks
    out["ci"] = ci
    return out
