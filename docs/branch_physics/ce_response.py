"""Static electronic reaction field for the Ce:YAG optical embedding probe.

Real restricted HF orbitals define an independent-particle polarizability.
Induced Hartree fields feed back to all orders (direct RPA). HF exchange
enters the reference orbitals. There is no exchange vertex, ionic relaxation,
or frequency dependence. An optional static electronic bath couples to the
quantum response through a negative-metric bare interaction.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def _spaces(mf, active):
    from pyscf.scf import hf

    if (
        not isinstance(mf, hf.RHF)
        or isinstance(mf, hf.KohnShamDFT)
        or mf.mol.spin
        or mf.mol.cart
        or not getattr(mf, "with_df", None)
        or mf.with_df.mol is not mf.mol
    ):
        raise ValueError("expected spherical closed-shell DF-RHF in one AO basis")
    if not mf.converged:
        raise ValueError("DF-RHF must be converged")
    mo, eps, occ = mf.mo_coeff, mf.mo_energy, mf.mo_occ
    s = mf.get_ovlp()
    if any(
        not np.isrealobj(x) or not np.all(np.isfinite(x))
        for x in (mo, eps, occ, active, s)
    ):
        raise ValueError(
            "real finite orbitals, energies, occupations and metric required"
        )
    filled, empty = occ == 2, occ == 0
    if (
        not filled.any()
        or not empty.any()
        or not np.all(filled | empty)
        or 2 * filled.sum() != mf.mol.nelectron
    ):
        raise ValueError("expected a closed shell with virtual orbitals")
    if active.ndim != 2 or active.shape[0] != len(s) or not active.shape[1]:
        raise ValueError("active must have shape (nao, n) with n > 0")
    if not np.allclose(mo.T @ s @ mo, np.eye(mo.shape[1]), atol=1e-8, rtol=0):
        raise ValueError("DF-RHF orbitals must be S-orthonormal")
    projection = mo.T @ s @ active
    if not (
        np.allclose(active.T @ s @ active, np.eye(active.shape[1]), atol=1e-8, rtol=0)
        and np.allclose(projection[filled], 0, atol=1e-8)
        and np.allclose(
            projection[empty].T @ projection[empty],
            np.eye(active.shape[1]),
            atol=1e-8,
            rtol=0,
        )
    ):
        raise ValueError("active must be S-orthonormal in the DF-RHF virtual space")
    gaps = eps[empty][None, :] - eps[filled, None]
    if np.min(gaps) <= 0:
        raise ValueError("nonpositive occupied-virtual gap in DF-RHF")
    return mo[:, filled], mo[:, empty], gaps


def _pairs(df, occupied, virtual, active, bath=None):
    """Transform metric-whitened, packed AO pairs without forming AO ERIs."""
    from itertools import chain

    from pyscf import lib

    if bath is not None:
        bath = np.asarray(bath)
        if (
            bath.ndim != 2
            or not len(bath)
            or not np.isrealobj(bath)
            or not np.all(np.isfinite(bath))
            or bath.shape[1] != len(active) * (len(active) + 1) // 2
        ):
            raise ValueError("expected nonempty finite real bath with packed AO pairs")
    naux = df.get_naoaux() + (0 if bath is None else len(bath))
    blocks = df.loop(blksize=64)
    if bath is not None:
        blocks = chain(
            blocks,
            (
                np.ascontiguousarray(bath[k : k + 64], dtype=float)
                for k in range(0, len(bath), 64)
            ),
        )
    closure = np.column_stack((active, occupied, virtual))
    ph = np.empty((naux, occupied.shape[1] * virtual.shape[1]))
    source = np.empty((naux, active.shape[1], closure.shape[1]))
    start = 0
    for block in blocks:
        if (
            not np.isrealobj(block)
            or block.shape[1] != len(active) * (len(active) + 1) // 2
        ):
            raise ValueError("expected real packed DF integrals")
        ao = lib.unpack_tril(block)
        stop = start + len(ao)
        ph[start:stop] = (occupied.T @ ao @ virtual).reshape(len(ao), -1)
        source[start:stop] = active.T @ ao @ closure
        start = stop
    if start != naux or naux == 0:
        raise ValueError("incomplete DF basis")
    return ph, source


def _blocks(df, occupied, virtual, active, gaps, bath):
    ph, source = _pairs(df, occupied, virtual, active, bath)
    # Two spins and the forward/backward poles at zero frequency.
    ph *= 2 / np.sqrt(gaps.ravel())
    return ph @ ph.T, source


def _reaction(kernel, naux):
    """R = (M+K)^(-1) - P, with M = diag(I,-I), P = diag(I,0).

    The negative of the bath Schur complement must be positive definite.
    A singular or indefinite complement signals a polarization instability.
    """
    dielectric = kernel[:naux, :naux].copy()
    dielectric.flat[:: naux + 1] += 1
    factor = cho_factor(dielectric)
    reaction = -cho_solve(factor, kernel[:naux, :naux])
    target = -kernel
    report = {}
    if len(kernel) > naux:
        cross = kernel[:naux, naux:]
        coupling = cho_solve(factor, cross)
        eye = np.eye(len(kernel) - naux)
        schur = eye - kernel[naux:, naux:] + cross.T @ coupling
        margin = np.linalg.eigvalsh(schur)[0]
        if not margin > 0:
            raise ArithmeticError("unstable coupled electronic bath")
        report["schur_min"] = float(margin)
        u = np.vstack((coupling, -eye))
        update = -u @ cho_solve(cho_factor(schur), u.T)
        update[:naux, :naux] += reaction
        reaction = update
        dielectric = kernel.copy()
        dielectric[:naux, :naux] += np.eye(naux)
        dielectric[naux:, naux:] -= eye
        target[:naux, naux:] = 0
        target[naux:, naux:] = eye
    residual = np.linalg.norm(dielectric @ reaction - target) / max(
        1.0, np.linalg.norm(target)
    )
    if not np.isfinite(residual) or residual > 1e-10:
        raise ArithmeticError(
            "static Dyson equation failed the auxiliary residual gate"
        )
    if not np.allclose(reaction, reaction.T, rtol=0, atol=1e-10):
        raise ArithmeticError("nonreciprocal reaction field")
    report["dyson_scaled_residual"] = float(residual)
    return (reaction + reaction.T) * 0.5, report


def _contract(kernel, source, naux, nocc):
    reaction, report = _reaction(kernel, naux)
    field = (reaction @ source.reshape(len(kernel), -1)).reshape(source.shape)

    def contract(span):
        return np.einsum("pab,pcb->ac", source[:, :, span], field[:, :, span])

    n = source.shape[1]
    local = contract(slice(n))
    filled = contract(slice(n, n + nocc))
    empty = contract(slice(n + nocc, None))
    return 0.5 * local, 0.5 * (filled + empty), -filled, report


def terms(mf, active, *, bath=None):
    """Return active COH, full COH, change in SEX (Ha), and diagnostics.

    active is a real (nao,n) S-orthonormal frame in the unoccupied space
    of the converged molecular DF-RHF object mf. All occupied-virtual
    pairs in that calculation, including transitions to active, screen
    every pair density. In Coulomb-whitened auxiliary coordinates,
    K = -chi0, D = I + K and D R = -K. Thus W - v = B.T R B. The linear
    solve enforces self-consistency of the induced density in linear response.

    Optional bath rows are real lower-triangular AO pairs in PySCF order.
    For Coulomb factors B and bath factors F the effective interaction is
    B.T B - F.T F. The subtracted bare v remains B.T B. The bath-only
    diagnostic omits all feedback from quantum electrons and is already
    included in the coupled result.

    For C_ac = sum_b (ab|W(0)-v|bc), the three matrices are C_active/2,
    C_all/2 and -C_occupied. The intermediate b is a fixed-spin electron.
    The latter two terms together correct bare HF exchange to static COHSEX
    in the finite orbital basis. The first term is an alternative restricted
    closure. Compare embedded and gas matrices in the same transported frame
    before adding their difference to a gas reference.
    """
    t0 = perf_counter()
    active = np.asarray(active)
    occupied, virtual, gaps = _spaces(mf, active)
    kernel, source = _blocks(mf.with_df, occupied, virtual, active, gaps, bath)
    naux = mf.with_df.get_naoaux()
    n = active.shape[1]
    nocc = occupied.shape[1]
    local, full, exchange, report = _contract(kernel, source, naux, nocc)
    if bath is not None:

        def outer(span):
            block = source[naux:, :, span]
            return np.einsum("pab,pcb->ac", block, block)

        report["bath_only_Ha"] = (
            0.5 * (outer(slice(n, n + nocc)) - outer(slice(n + nocc, None)))
        ).tolist()
    report.update(
        model="static direct RPA on DF-RHF, all retained particle-hole pairs",
        n_occ=nocc,
        n_vir=virtual.shape[1],
        n_aux=naux,
        n_bath=len(kernel) - naux,
        n_active=n,
        gap_min_Ha=float(gaps.min()),
        wall_s=perf_counter() - t0,
    )
    return local, full, exchange, report


def screen(mf, active, *, bath=None):
    """Return only the active-space Coulomb-hole matrix (Ha) and diagnostics."""
    local, _, _, report = terms(mf, active, bath=bath)
    return local, report


def _check_boundary(energies, selected):
    if (
        selected.any()
        and not selected.all()
        and np.min(abs(energies[selected, None] - energies[~selected])) < 1e-8
    ):
        raise ValueError("diagnostic would split a degenerate orbital block")


def sensitivity(mf, active, *, bath=None):
    """Counterfactual COH + delta SEX matrices in Ha, never predictions.

    Keep the reference, gaps and entire intermediate closure fixed. Only
    change the independent particle-hole polarizability. The first seven
    columns must span the transported 4f frame, followed by five 5d columns.
    one_f tests diagonal Pauli blocking by one electron averaged over 14
    spin states. no_transfer vetoes oxygen-majority occupied transitions
    into this entire invariant block. Neither is a consistent vertex.
    """
    t0 = perf_counter()
    active = np.asarray(active)
    occ, vir, gaps = _spaces(mf, active)
    if active.shape[1] != 12:
        raise ValueError("expected the full 4f and 5d frame")
    s = mf.get_ovlp()
    u = vir.T @ s @ active
    weight = (u**2).sum(axis=1)
    into = weight > 0.5
    error = np.max(abs(weight - into))
    ev = mf.mo_energy[mf.mo_occ == 0]
    residual = np.linalg.norm(ev[:, None] * u - u @ (u.T @ (ev[:, None] * u)))
    if into.sum() != 12 or error > 1e-7 or residual > 1e-6:
        raise ValueError("expected an invariant 12-orbital virtual block")
    _check_boundary(ev, into)
    f = u[:, :7] @ u[:, :7].T
    fproj = np.diag(f)
    # A diagonal occupation proxy has no invariant meaning if an exactly
    # degenerate block contains inequivalent 4f projections.
    equal = abs(ev[:, None] - ev) < 1e-8
    if np.any(equal & (abs(f - np.diag(fproj)) > 1e-7)) or np.any(
        equal & (abs(fproj[:, None] - fproj) > 1e-7)
    ):
        raise ValueError("ambiguous 4f weight in a degenerate virtual block")
    oxygen = np.zeros(len(occ), dtype=bool)
    for i, (_, _, lo, hi) in enumerate(mf.mol.aoslice_by_atom()):
        if mf.mol.atom_pure_symbol(i) == "O":
            oxygen[lo:hi] = True
    oxy = (occ[oxygen] * (s @ occ)[oxygen]).sum(axis=0)
    ligand = oxy > 0.5
    if np.min(abs(oxy - 0.5)) < 1e-8:
        raise ValueError("ambiguous oxygen Mulliken partition")
    _check_boundary(mf.mo_energy[mf.mo_occ == 2], ligand)
    veto = ligand[:, None] & into
    ph, source = _pairs(mf.with_df, occ, vir, active, bath)
    report = dict(
        diagnostic_only=True,
        n_active=int(into.sum()),
        n_oxygen_occ=int(ligand.sum()),
        n_vetoed=int(veto.sum()),
        n_ph=gaps.size,
        active_weight_error=float(error),
        invariant_residual_Ha=float(residual),
        oxygen_weight_range=[float(oxy.min()), float(oxy.max())],
        oxygen_margin=float(np.min(abs(oxy - 0.5))),
        f_weight_range=[float(fproj[into].min()), float(fproj[into].max())],
        f_weight_sum=float(fproj.sum()),
    )
    matrices = {}
    for name, blocked in (("one_f", fproj[None, :] / 14), ("no_transfer", veto)):
        b = ph * (2 * np.sqrt((1 - blocked) / gaps).ravel())
        _, coh, sex, report[name] = _contract(
            b @ b.T, source, mf.with_df.get_naoaux(), len(oxy)
        )
        matrices[name] = coh + sex
    report["wall_s"] = perf_counter() - t0
    return matrices, report
