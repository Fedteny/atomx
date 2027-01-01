"""Fixed-orbital spin-adapted charge-transfer diagnostic.

Project one isolated TDHF transition onto its leading natural transition
orbital pair. A separate singlet CSF calculation holds that hole and
electron fixed and relaxes the closed spectators. Never add the resulting
energy to TDHF. All matrix elements are in Ha and length gauge.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh, null_space

from atomx.constants import HARTREE_EV
from docs.branch_physics import ce_bath, ce_response


def _pair(occ, vir, density):
    if (
        density.shape != (occ.shape[1], vir.shape[1])
        or not np.isrealobj(density)
        or not np.all(np.isfinite(density))
        or not density.size
    ):
        raise ValueError("real occupied x virtual transition density required")
    u, s, vt = np.linalg.svd(density, full_matrices=False)
    if not s[0] > 0 or (len(s) > 1 and s[0] - s[1] < 1e-8 * s[0]):
        raise ValueError("unresolved leading orbital pair")
    return occ @ u[:, 0], vir @ vt[0], float(s[0] ** 2 / (s @ s))


def _csf(mf, h, p):
    """Return the frozen singlet gap and the constant open-shell correction.

    The spin-averaged density gives spurious (hh|hh)/4+(pp|pp)/4
    and gives exchange -K_hp/2 instead of +K_hp. Both are fixed when
    only the doubly occupied orbitals change.
    """
    f = mf.get_fock()
    j, k = mf.get_jk(mf.mol, np.array([np.outer(h, h), np.outer(p, p)]), hermi=1)
    gap = p @ f @ p - h @ f @ h
    direct = p @ j[0] @ p
    exchange = p @ k[0] @ p
    correction = 1.5 * exchange - 0.25 * (h @ j[0] @ h + p @ j[1] @ p)
    return (
        gap - direct + 2 * exchange,
        correction,
        dict(
            orbital_gap_Ha=float(gap),
            direct_Ha=float(direct),
            exchange_Ha=float(exchange),
        ),
    )


def _field(mf, bath, d):
    """Potential and differential polarization about the N-electron field."""
    from pyscf import lib

    g = mf.get_veff(mf.mol, d)
    if bath is None:
        return g, g, 0.0
    z = bath @ ce_bath._pair(d)
    return g, g - lib.unpack_tril(bath.T @ z), -0.5 * float(z @ z)


def evaluate(mf, occ, vir, density, *, bath=None, compare_clamped=False):
    """Compare at fixed ground-state potential, holding only induced dipoles fixed in the control."""
    if bool(getattr(mf, "ce_fixed_bath", False)) != (bath is not None):
        raise ValueError("mismatched stationary bath")
    if (
        occ.ndim != 2
        or vir.ndim != 2
        or not np.isrealobj(occ)
        or occ.shape[1] < 2
        or vir.shape[1] < 2
    ):
        raise ValueError(
            "need a real spectator frame with both occupied and empty orbitals"
        )
    ce_response._spaces(mf, vir)
    if bath is not None and (
        bath.ndim != 2
        or not len(bath)
        or not np.isrealobj(bath)
        or not np.isfinite(bath).all()
        or bath.shape[1] != mf.mol.nao * (mf.mol.nao + 1) // 2
    ):
        raise ValueError("invalid packed bath")
    h, p, weight = _pair(occ, vir, density)
    s = mf.get_ovlp()
    mo = np.column_stack((occ, vir))
    no = occ.shape[1]
    if (
        mo.shape != (len(s), len(s))
        or not np.allclose(mo.T @ s @ mo, np.eye(len(s)), rtol=0, atol=1e-8)
        or not np.allclose(mf.make_rdm1(), 2 * occ @ occ.T, rtol=0, atol=1e-8)
    ):
        raise ValueError("incomplete ground-state orbital frame")
    frozen, shift, report = _csf(mf, h, p)
    args = (mf, occ, vir, h, p, weight, s, no, frozen, shift)
    result = _relax(*args, report.copy(), bath)
    if compare_clamped and bath is not None:
        fixed = _relax(*args, report, None)
        if result["relaxed_Ha"] > fixed["relaxed_Ha"] + 1e-8:
            raise ArithmeticError("polarization increased variational energy")
        result["clamped"] = fixed
    return result


def _relax(mf, occ, vir, h, p, weight, s, no, frozen, shift, report, bath):
    from pyscf import lib

    spectator = occ @ null_space((h @ s @ occ)[None, :])
    q = np.column_stack((spectator, vir @ null_space((p @ s @ vir)[None, :])))
    f0 = mf.get_fock()
    val = np.outer(h, h) + np.outer(p, p)
    work = val - mf.make_rdm1()
    diis = lib.diis.DIIS()
    diis.space = 10
    c = spectator
    for step in range(1, 61):
        delta = work + 2 * c @ c.T
        g, v, pol = _field(mf, bath, delta)
        energy = float(np.vdot(delta, f0 + 0.5 * g).real + shift + pol)
        if step == 1:
            if abs(energy - pol - frozen) > 1e-8:
                raise ArithmeticError("singlet integral check failed")
            report.update(initial_Ha=energy, initial_bath_Ha=pol)
        f = q.T @ (f0 + v) @ q
        projection = q.T @ s @ c
        projector = projection @ projection.T
        error = f @ projector - projector @ f
        gradient = float(np.linalg.norm(error))
        if gradient < 1e-7:
            e, u = eigh(f)
            gap = e[no - 1] - e[no - 2]
            if (
                gap > 0
                and np.linalg.norm(projector - u[:, : no - 1] @ u[:, : no - 1].T) < 1e-6
            ):
                break
        c = q @ eigh(diis.update(f, error))[1][:, : no - 1]
    else:
        raise ArithmeticError("fixed-pair singlet relaxation did not converge")
    exclusion = np.linalg.norm(c.T @ s @ np.column_stack((h, p)))
    if not (exclusion < 1e-9 and 0 < energy <= report["initial_Ha"] + 1e-8):
        raise ArithmeticError("nonvariational or collapsed singlet")
    # Only h -> p can connect the bra and ket. The two spectator spin
    # determinants multiply. The singlet adds the two spin paths coherently.
    overlap = float(np.linalg.det(spectator.T @ s @ c) ** 2)
    mu = h @ mf.mol.intor_symmetric("int1e_r", comp=3) @ p
    report.update(
        status="fixed NTO pair",
        leading_fraction=weight,
        frozen_Ha=float(frozen),
        relaxed_Ha=energy,
        relaxed_eV=energy * HARTREE_EV,
        relaxed_bath_Ha=pol,
        gradient_Ha=gradient,
        cycles=step,
        exclusion=float(exclusion),
        spectator_gap_Ha=float(gap),
        spectator_overlap=overlap,
        oscillator_strength=float((4 / 3) * energy * overlap**2 * (mu @ mu)),
    )
    return report
