"""Neutral singlet charge transfer in the closed-shell Ce:YAG reference.

All particle-hole pairs enter the electronic eigenproblem. The exterior
dipoles respond statically to induced charge. The probe is bare, length-
gauge E1 with neither a local optical field nor an exterior dipole vertex.
Polarization axes are the Cartesian axes of the cluster. See ce_ct.md.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy.linalg import eigh, solve_triangular

from atomx.constants import HARTREE_EV
from docs.branch_physics import ce_tdhf

_DEGENERACY_HA = 1e-8
_F_FLOOR = 1e-10
_CT_MAJORITY = 0.5


def _count(energies, requested, total):
    """Keep the entire boundary multiplet, or fail if its end is unknown."""
    count = requested
    while (
        count < len(energies)
        and energies[count] - energies[count - 1] <= _DEGENERACY_HA
    ):
        count += 1
    if count == len(energies) < total:
        raise ValueError("unresolved boundary multiplet, increase nroots")
    return count


def _modes(plus, minus, nroots):
    """Cholesky reduction with both first-order residuals in the native space."""
    n = len(plus)
    # In direct RPA, A-B is exactly the diagonal gap. Keep the full
    # exchange block whenever even one off-diagonal entry is nonzero.
    diagonal = np.all(minus.diagonal() > 0) and np.count_nonzero(minus) == n
    if diagonal:
        root = np.sqrt(minus.diagonal())[:, None]
        h = root * plus * root.T
    else:
        l = ce_tdhf._factor(minus)
        h = l.T @ (plus @ l)
    # No spatial symmetry is assumed for an individual compensating ion.
    sq, z = eigh(
        h,
        subset_by_index=(0, min(nroots + 16, n) - 1),
        driver="evr",
        overwrite_a=True,
    )
    if not np.all(np.isfinite(sq)) or sq[0] <= 0:
        raise ArithmeticError("unstable singlet response")
    w = np.sqrt(sq)
    count = _count(w, nroots, n)
    w, z = w[:count], z[:, :count]
    if diagonal:
        p = z * root / np.sqrt(w)
        q = z / root * np.sqrt(w)
    else:
        p = (l @ z) / np.sqrt(w)
        q = solve_triangular(l, z, lower=True, trans="T") * np.sqrt(w)
    err = max(
        np.linalg.norm(plus @ p - q * w, axis=0).max(),
        np.linalg.norm(minus @ q - p * w, axis=0).max(),
    )
    metric = np.max(abs(p.T @ q - np.eye(count)))
    if not (err < 1e-8 and metric < 1e-10):
        raise ArithmeticError("TDHF residual or normalization failed")
    return w, p, dict(residual_Ha=float(err), metric_error=float(metric))


def _mask(mol, symbol, ell):
    """All radial contractions of the specified species and angular momentum."""
    mask = np.zeros(mol.nao, dtype=bool)
    loc = mol.ao_loc_nr()
    for i in range(mol.nbas):
        if (
            mol.atom_pure_symbol(mol.bas_atom(i)) == symbol
            and mol.bas_angular(i) == ell
        ):
            mask[loc[i] : loc[i + 1]] = True
    return mask


def _projectors(mf, active, occ, vir):
    s = mf.get_ovlp()
    d, u = np.linalg.eigh(s)
    if d[0] <= 0:
        raise ValueError("positive AO metric required")
    lowdin = (u * np.sqrt(d)) @ u.T
    # All O p contractions on the occupied side proxy the valence 2p
    # shell. The angular Ce f AO mask also includes non-valence radials.
    hole = lowdin[_mask(mf.mol, "O", 1)] @ occ
    if not len(hole):
        raise ValueError("no oxygen p basis functions")
    ce_f = vir.T @ lowdin[:, _mask(mf.mol, "Ce", 3)]
    electron = vir.T @ s @ active
    return hole, electron, ce_f


def _lines(w, p, dipole, projectors, all_mode_f):
    """Rotation-invariant multiplet observables, using the X+Y density.

    The transition density projected onto oxygen p rows and transported
    4f columns defines CT character. Its norm is divided by the norm of
    the full transition density, summing over each complete multiplet.
    Classification never rescales an optical amplitude.
    """
    hole, electron, ce_f = projectors
    no = hole.shape[1]
    density = p.T.reshape(len(w), no, -1)
    op = hole @ density
    f = density @ electron[:, :7]
    opf = op @ electron[:, :7]
    opd = op @ electron[:, 7:]
    op_ce = op @ ce_f
    mu = np.sqrt(2) * (dipole @ p).T
    boundaries = 1 + np.flatnonzero(np.diff(w) > _DEGENERACY_HA)
    start = 0
    cumulative = 0.0
    cumulative_ct = 0.0
    lines = []
    for stop in [*boundaries, len(w)]:
        block = slice(start, stop)
        energy = float(np.mean(w[block]))
        norm2 = np.sum(density[block] ** 2)
        tensor = 2 * (mu[block].T * w[block]) @ mu[block]
        strength = float(np.trace(tensor) / 3)
        cumulative += strength
        weight = float(np.sum(opf[block] ** 2) / norm2)
        if weight >= _CT_MAJORITY:
            cumulative_ct += strength
        lines.append(
            dict(
                first_root=start + 1,
                multiplicity=int(stop - start),
                energy_Ha=energy,
                energy_eV=energy * HARTREE_EV,
                spread_Ha=float(np.ptp(w[block])),
                oscillator_strength=strength,
                f_tensor=tensor.tolist(),
                cumulative_f=cumulative,
                cumulative_ct_f=cumulative_ct,
                oxygen_p_to_ce_f=float(np.sum(op_ce[block] ** 2) / norm2)
                if ce_f.shape[1]
                else None,
                oxygen_p=float(np.sum(op[block] ** 2) / norm2),
                to_4f=float(np.sum(f[block] ** 2) / norm2),
                oxygen_p_to_4f=weight,
                oxygen_p_to_5d=float(np.sum(opd[block] ** 2) / norm2),
            )
        )
        start = int(stop)
    if not 0 <= cumulative <= all_mode_f + 1e-9:
        raise ArithmeticError("invalid oscillator-strength closure")
    ct = [line for line in lines if line["oxygen_p_to_4f"] >= _CT_MAJORITY]
    bright = [line for line in ct if line["oscillator_strength"] > _F_FLOOR]
    total = sum(line["oscillator_strength"] for line in ct)
    moment = sum(line["energy_eV"] * line["oscillator_strength"] for line in ct)
    return dict(
        lines=lines,
        n_roots=len(w),
        low_mode_f=cumulative,
        all_mode_f=float(all_mode_f),
        first_ct=ct[0] if ct else None,
        first_bright_ct=bright[0] if bright else None,
        strongest_ct=max(ct, key=lambda line: line["oscillator_strength"])
        if bright
        else None,
        ct_strength=total,
        ct_centroid_eV=moment / total if bright else None,
    )


def _decompose(df, occ, vir, gaps, ph, density, energy):
    """Resolve P.T (A+B) P on a single normalized mode, P=X+Y.

    Contract K and L against the mode before summing auxiliary indices.
    The expansion is an identity within one state, not a binding energy
    obtained by matching different root indices.
    """
    from pyscf import lib

    naux = df.get_naoaux()
    s = ph @ density.ravel()
    k = crossed = 0.0
    count = 0
    for packed in df.loop(blksize=32):
        factors = lib.unpack_tril(packed)
        oo = occ.T @ factors @ occ
        vv = vir.T @ factors @ vir
        k += np.sum(oo * (density @ vv @ density.T))
        ia = ph[count : count + len(packed)].reshape(len(packed), *gaps.shape)
        t = ia @ density.T
        crossed += np.sum(t * t.transpose(0, 2, 1))
        count += len(packed)
    result = dict(
        gap=float(np.sum(gaps * density**2)),
        J=float(4 * (s[:naux] @ s[:naux])),
        K=-float(k),
        L=-float(crossed),
        bath=float(-4 * (s[naux:] @ s[naux:])),
    )
    error = abs(sum(result.values()) - energy)
    if count != naux or not error < 1e-8:
        raise ArithmeticError("TDHF same-state decomposition failed")
    result.update(total=sum(result.values()), residual=error)
    return result


def _specific(mf, occ, vir, line, density, on_bright):
    if on_bright is None:
        return dict(status="disabled"), 0.0
    if line is None:
        return dict(status="no_bright_ct"), 0.0
    if line["multiplicity"] != 1:
        return dict(status="degenerate"), 0.0
    start = perf_counter()
    result = on_bright(mf, occ, vir, density)
    if not isinstance(result, dict):
        raise TypeError("on_bright must return a report dictionary")
    return result, perf_counter() - start


def _interacting(mf, occ, vir, gaps, ph, nroots, dipole, projectors, exchange):
    start = perf_counter()
    plus, minus = ce_tdhf._blocks(
        mf.with_df, occ, vir, gaps, ph, include_minus=True, exchange=exchange
    )
    built = perf_counter()
    w, p, check = _modes(plus, minus, nroots)
    # sum_n omega_n P_n P_n.T = A-B,  P_n=X_n+Y_n
    result = _lines(
        w, p, dipole, projectors, (4 / 3) * np.sum((dipole @ minus) * dipole)
    )
    transition = None
    if exchange:
        for kind in ("first_ct", "first_bright_ct"):
            line = result[kind]
            if line is None or line["multiplicity"] != 1:
                continue
            mode = p[:, line["first_root"] - 1].reshape(gaps.shape).copy()
            if "decomposition_Ha" not in line:
                line["decomposition_Ha"] = _decompose(
                    mf.with_df, occ, vir, gaps, ph, mode, line["energy_Ha"]
                )
            if kind == "first_bright_ct":
                transition = mode
    result.update(check, build_s=built - start, solve_s=perf_counter() - built)
    return result, transition


def evaluate(mf, active, bath=None, *, nroots=32, on_bright=None):
    """Compare independent pairs, direct RPA and TDHF on exactly the same RHF snapshot.

    Supply the transported 12-column 4f,5d frame from ce_host.dress.
    nroots counts the lowest modes, including dark states. CT strength
    and centroid are restricted to this prefix. first_bright_ct uses a
    numerical floor, never an instrumental detection threshold. The
    all-mode sum is the exact energy-weighted sum in the finite space,
    not a continuum sum rule or a measured absolute intensity.
    The optional callback receives (mf,occ,vir,P) for a nondegenerate
    TDHF first bright CT line only. P=X+Y with P.T Q=1, Q=X-Y.
    """
    start = perf_counter()
    active = np.asarray(active)
    if active.ndim != 2 or active.shape[1] != 12:
        raise ValueError("expected transported 4f and 5d frame")
    if bool(getattr(mf, "ce_fixed_bath", False)) != (bath is not None):
        raise ValueError("require the reference bath for both solvers")
    occ, vir, gaps, ph, _, size = ce_tdhf._pairs(mf, active, bath)
    n = gaps.size
    if (
        isinstance(nroots, bool)
        or not isinstance(nroots, int)
        or not 1 <= nroots <= min(n, 512)
    ):
        raise ValueError("nroots must be in the full pair space and at most 512")
    position = mf.mol.intor_symmetric("int1e_r", comp=3)
    dipole = (occ.T @ position @ vir).reshape(3, n)
    projectors = _projectors(mf, active, occ, vir)
    order = np.argsort(gaps.ravel())
    sorted_gaps = gaps.ravel()[order]
    count = _count(sorted_gaps, nroots, n)
    p = np.zeros((n, count))
    p[order[:count], np.arange(count)] = 1
    independent = _lines(
        sorted_gaps[:count],
        p,
        dipole,
        projectors,
        (4 / 3) * np.sum(gaps.ravel() * dipole**2),
    )
    t1 = perf_counter()
    args = (mf, occ, vir, gaps, ph, nroots, dipole, projectors)
    rpa, _ = _interacting(*args, exchange=False)
    tdhf, density = _interacting(*args, exchange=True)
    state, elapsed = _specific(
        mf, occ, vir, tdhf["first_bright_ct"], density, on_bright
    )
    return dict(
        rpa=rpa,
        independent=independent,
        tdhf=tdhf,
        state_specific=state,
        state_specific_s=elapsed,
        n_ph=n,
        n_aux=mf.with_df.get_naoaux(),
        n_bath=0 if bath is None else len(bath),
        requested_roots=nroots,
        degeneracy_Ha=_DEGENERACY_HA,
        minimum_ct_weight=_CT_MAJORITY,
        numerical_f_floor=_F_FLOOR,
        estimated_workspace_bytes=size,
        independent_s=t1 - start,
        wall_s=perf_counter() - start,
    )
