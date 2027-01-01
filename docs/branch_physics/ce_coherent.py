"""Spin-adapted superposition of fixed NTO promotions in one spectator field.

The normalized rank-k part of one real X+Y defines amplitudes, not a
population mixture. All selected holes and particles are held fixed.
Common doubly occupied spectators and optionally the real CSF coefficients
vary. This independent variational diagnostic must never be added to TDHF
or identified with an optical edge.
Energies are in Ha unless otherwise indicated, dipoles in length gauge.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy.linalg import block_diag, eigh, null_space, solve_triangular

from atomx.constants import HARTREE_EV
from docs.branch_physics import ce_response, ce_singlet, ce_tdhf


def _frame(mf, occ, vir, density, pairs, bath):
    if bool(getattr(mf, "ce_fixed_bath", False)) != (bath is not None):
        raise ValueError("mismatched stationary bath")
    n = mf.mol.nao
    if bath is not None and (
        bath.ndim != 2
        or not len(bath)
        or not np.isrealobj(bath)
        or not np.isfinite(bath).all()
        or bath.shape[1] != n * (n + 1) // 2
    ):
        raise ValueError("invalid packed bath")
    ce_response._spaces(mf, vir)
    if occ.ndim != 2 or not np.isrealobj(occ) or occ.shape[0] != n:
        raise ValueError("real occupied frame required")
    s = mf.get_ovlp()
    mo = np.column_stack((occ, vir))
    if (
        mo.shape != (n, n)
        or not np.allclose(mo.T @ s @ mo, np.eye(n), rtol=0, atol=1e-8)
        or not np.allclose(mf.make_rdm1(), 2 * occ @ occ.T, rtol=0, atol=1e-8)
    ):
        raise ValueError("incomplete ground-state orbital frame")
    if (
        density.shape != (occ.shape[1], vir.shape[1])
        or not np.isrealobj(density)
        or not np.all(np.isfinite(density))
    ):
        raise ValueError("real occupied x virtual transition density required")
    if (
        isinstance(pairs, bool)
        or not isinstance(pairs, int)
        or not 1 <= pairs <= min(density.shape)
    ):
        raise ValueError("invalid number of NTO pairs")
    u, w, vt = np.linalg.svd(density, full_matrices=True)
    following = w[pairs] if pairs < len(w) else 0.0
    if not w[0] > 0 or w[pairs - 1] - following < 1e-8 * w[0]:
        raise ValueError("unresolved NTO truncation boundary")
    return s, occ @ u, vir @ vt.T, w


def _csf(df, h, p):
    """Frozen singlet matrix and correction to RHF evaluated on the 1-RDM.

    For i!=j, two distinct promotions differ in two spin orbitals.
    Their off-diagonal energy is 2(hi pi|hj pj)-(hi hj|pi pj).
    Their off-diagonal 1-RDM vanishes, so the correlated part of the
    energy at fixed amplitudes is independent of the common spectators.
    """
    hp = np.column_stack((h, p))
    # Transform bare integrals only. The bath acts on the combined density.
    _, z = ce_response._pairs(df, h[:, :0], p[:, :0], hp)
    k = h.shape[1]
    t = np.diagonal(z[:, :k, k:], axis1=1, axis2=2)
    direct = np.einsum("aij,aij->ij", z[:, :k, :k], z[:, k:, k:])
    interaction = 2 * (t.T @ t) - direct
    # R_ij = Tr[delta_i (J - K/2) delta_j], delta_i = pp^T - hh^T.
    charge = np.diagonal(z, axis1=1, axis2=2)
    metric = charge.T @ charge - 0.5 * np.einsum("aij,aij->ij", z, z)
    r = metric[k:, k:] + metric[:k, :k] - metric[k:, :k] - metric[:k, k:]
    return interaction, r


def _coefficient_hessian(mf, bath, w, a, h, p, mo, no):
    """Joint rotation Hessian / 4. Differentiate the mixed density once.

    In coefficient tangent direction u, dD/2=sum_i a_i u_i delta_i.
    The coefficient block has only the nonlinear bath curvature beyond
    the singlet matrix. Mixed orbital derivatives also contain bare J,K.
    """
    u = null_space(a[None, :])
    tangent = a[:, None] * u
    block = 0.5 * (u.T @ w @ u - (a @ w @ a) * np.eye(u.shape[1]))
    cross = []
    for i, b in enumerate(tangent.T):
        d = (p * b) @ p.T - (h * b) @ h.T
        g, v, _ = ce_singlet._field(mf, bath, d)
        block[:, i] += tangent.T @ np.diag(p.T @ (v - g) @ p - h.T @ (v - g) @ h)
        cross.append(2 * (mo[:, :no].T @ v @ mo[:, no:]).ravel())
    return block, np.column_stack(cross)


def _stability(mf, f, q, coefficients, no, bath, joint=None):
    """Real restricted orbital Hessian divided by four in the spectator space."""
    start = perf_counter()
    eps = np.diag(coefficients.T @ f @ coefficients)
    mo = q @ coefficients
    occ, vir = mo[:, :no], mo[:, no:]
    gaps = eps[no:][None, :] - eps[:no, None]
    size = ce_tdhf._budget(
        gaps.size,
        mf.with_df.get_naoaux() + (0 if bath is None else len(bath)),
        len(q),
        0,
    )
    ph, _ = ce_response._pairs(mf.with_df, occ, vir, q[:, :0], bath)
    plus, _ = ce_tdhf._blocks(
        mf.with_df, occ, vir, gaps, ph, include_minus=False, exchange=True
    )
    factor = ce_tdhf._factor(plus)
    if joint is not None:
        block, cross = _coefficient_hessian(mf, bath, *joint, mo, no)
        x = solve_triangular(factor, cross, lower=True)
        ce_tdhf._factor(block - x.T @ x)
    return dict(
        status="positive definite",
        dimension=int(gaps.size) + (0 if joint is None else len(block)),
        estimated_workspace_bytes=size,
        wall_s=perf_counter() - start,
    )


def _relax(
    mf,
    bath,
    s,
    f0,
    spectator,
    empty,
    h,
    p,
    initial,
    interaction,
    r,
    dipoles,
    report,
    check_stability,
    optimize,
):
    from pyscf import lib

    active = np.column_stack((h, p))
    q = np.column_stack((spectator, empty))
    no = spectator.shape[1]
    rotatable = no > 0 and empty.shape[1] > 0
    orbital_dim = q.shape[1]
    diis = lib.diis.DIIS()
    diis.space = 10
    c = spectator
    a = initial
    lowest = 1.0
    vary = optimize and len(a) > 1
    for step in range(1, 61):
        prob = a**2
        delta0 = (p * prob) @ p.T - (h * prob) @ h.T
        delta = delta0 + 2 * (c @ c.T - spectator @ spectator.T)
        g, v, pol = ce_singlet._field(mf, bath, delta)
        shift = a @ interaction @ a - 0.5 * (prob @ r @ prob)
        energy = float(np.vdot(delta, f0 + 0.5 * g).real + shift + pol)
        if step == 1:
            if abs(energy - pol - report["frozen_Ha"]) > 1e-8:
                raise ArithmeticError("singlet integral check failed")
            report.update(initial_Ha=energy, initial_bath_Ha=pol)
        # Remove the spin-averaged active interaction from the Fock gap.
        # The bath remains at the current joint density in both derivatives.
        full = f0 + v
        w = interaction + np.diag(np.diag(p.T @ full @ p - h.T @ full @ h) - r @ prob)
        residual = w @ a - (a @ w @ a) * a
        coeff_grad = float(np.linalg.norm(residual))
        f = q.T @ full @ q
        projection = q.T @ s @ c
        projector = projection @ projection.T
        error = f @ projector - projector @ f
        gradient = float(np.linalg.norm(error))
        if gradient < 1e-7 and (not vary or coeff_grad < 1e-8):
            e, u = eigh(f)
            gap = float(e[no] - e[no - 1]) if rotatable else None
            if not rotatable or (
                gap > 0 and np.linalg.norm(projector - u[:, :no] @ u[:, :no].T) < 1e-6
            ):
                if vary:
                    ew, ua = eigh(w)
                    if ew[1] - ew[0] < 1e-8 or abs(a @ ua[:, 0]) ** 2 < 1 - 1e-8:
                        raise ArithmeticError("unresolved or switched CSF root")
                break
        if vary:
            diff = np.outer(residual, a) - np.outer(a, residual)
            joint = diis.update(block_diag(f, w), block_diag(error, diff))
            f = joint[:orbital_dim, :orbital_dim]
            a = eigh(joint[-len(a) :, -len(a) :])[1][:, 0]
            # Fix the global phase and require a unique majority overlap
            # with the initial normalized state throughout the iteration.
            a *= np.sign(a @ initial)
            lowest = min(lowest, float((a @ initial) ** 2))
            if not lowest > 0.5:
                raise ArithmeticError("lost the initial CSF branch")
        else:
            f = diis.update(f, error)
        if rotatable:
            c = q @ eigh(f)[1][:, :no]
    else:
        raise ArithmeticError("common spectator relaxation did not converge")
    exclusion = float(np.linalg.norm(c.T @ s @ active))
    if not (
        exclusion < 1e-9
        and gradient < 1e-7
        and 0 < energy <= report["initial_Ha"] + 1e-8
    ):
        raise ArithmeticError("nonvariational or collapsed singlet")
    stability = dict(status="not checked")
    if gap is None:
        stability = dict(status="no spectator rotations", dimension=0)
        if vary and check_stability:
            block, _ = _coefficient_hessian(mf, bath, w, a, h, p, q, no)
            ce_tdhf._factor(block)
            stability = dict(status="positive definite", dimension=len(block))
        elif vary:
            stability = dict(status="not checked")
    elif check_stability:
        joint = (w, a, h, p) if vary else None
        stability = _stability(mf, f, q, u, no, bath, joint)
    overlap = float(np.linalg.det(spectator.T @ s @ c) ** 2)
    # The same two spectator determinants multiply every transition path.
    mu = overlap * (dipoles @ a)
    strength = float((2 / 3) * energy * (mu @ mu))
    incoherent = (
        float(np.sum((dipoles * a) ** 2))
        if report["off_diagonal_Ha"] is not None
        else None
    )
    report.update(
        optimize_coefficients=optimize,
        initial_amplitudes=initial.tolist(),
        amplitudes=a.tolist(),
        fidelity=float((initial @ a) ** 2),
        min_fidelity=lowest,
        initial_final_overlap=float(overlap * (initial @ a)),
        coefficient_gap_Ha=float(ew[1] - ew[0]) if vary else None,
        coefficient_gradient_Ha=coeff_grad,
        relaxed_off_diagonal_Ha=float(
            a @ interaction @ a - (a**2) @ np.diag(interaction)
        )
        if incoherent is not None
        else None,
        incoherent_dipole_norm2=incoherent,
        relaxed_Ha=energy,
        relaxed_eV=energy * HARTREE_EV,
        relaxed_bath_Ha=pol,
        gradient_Ha=gradient,
        cycles=step,
        exclusion=exclusion,
        spectator_gap_Ha=gap,
        spectator_overlap=overlap,
        stability=stability,
        transition_dipole_au=mu.tolist(),
        oscillator_strength=strength,
        interference_f=None
        if incoherent is None
        else float(strength - (2 / 3) * energy * overlap**2 * incoherent),
    )
    return report


def evaluate(
    mf,
    occ,
    vir,
    density,
    *,
    bath=None,
    pairs=2,
    compare_clamped=False,
    check_stability=True,
    optimize_coefficients=False,
):
    """Evaluate one mode for ce_bright, retaining exactly the requested rank.

    Degenerate singular values cannot be split. Within a retained degenerate
    block the total energy and dipole are unique but a diagonal/incoherent
    decomposition depends on the chosen NTO basis and is not reported.
    Optimizing diagonal-pair amplitudes then has no unique meaning and
    is rejected. Fidelity is the squared CSF coefficient overlap, not the
    spectator overlap. Their signed amplitude product gives the full CSF
    overlap with the unrelaxed rank-k state. coefficient_gradient_Ha is
    the norm of the projected eigenvector residual (half the derivative
    on the unit sphere). It is diagnostic when amplitudes are frozen.
    Stability covers real restricted spectator rotations and, if varied,
    the normalized coefficient tangent space, including mixed derivatives.
    """
    s, occupied, virtual, w = _frame(mf, occ, vir, density, pairs, bath)
    h, p = occupied[:, :pairs], virtual[:, :pairs]
    c = w[:pairs] / np.linalg.norm(w[:pairs])
    resolved = bool(np.all(-np.diff(w[:pairs]) >= 1e-8 * w[0]))
    f0 = mf.get_fock()
    if optimize_coefficients and not resolved:
        raise ValueError("ambiguous degenerate pair amplitudes")
    interaction, r = _csf(mf.with_df, h, p)
    gap = np.diag(p.T @ f0 @ p - h.T @ f0 @ h)
    frozen = (c**2) @ gap + c @ interaction @ c
    off = c @ interaction @ c - (c**2) @ np.diag(interaction)
    position = mf.mol.intor_symmetric("int1e_r", comp=3)
    dipoles = np.sqrt(2) * np.diagonal(h.T @ position @ p, axis1=1, axis2=2)
    fractions = w**2 / (w @ w)
    report = dict(
        status="fixed NTO pairs",
        pairs=pairs,
        leading_fraction=float(fractions[0]),
        retained_fraction=float(fractions[:pairs].sum()),
        fractions=fractions.tolist(),
        frozen_Ha=float(frozen),
        off_diagonal_Ha=float(off) if resolved else None,
        frozen_transition_dipole_au=(dipoles @ c).tolist(),
    )
    args = (
        s,
        f0,
        occupied[:, pairs:],
        virtual[:, pairs:],
        h,
        p,
        c,
        interaction,
        r,
        dipoles,
    )
    result = _relax(
        mf, bath, *args, report.copy(), check_stability, optimize_coefficients
    )
    if compare_clamped and bath is not None:
        fixed = _relax(mf, None, *args, report, check_stability, optimize_coefficients)
        if result["relaxed_Ha"] > fixed["relaxed_Ha"] + 1e-8:
            raise ArithmeticError("polarization increased variational energy")
        result["clamped"] = fixed
    return result
