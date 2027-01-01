"""Crystal-field operator in the m-scheme sparse CI.

V_CF = sum_{k,q} A^q_k r^k C^q_k(rhat),   C^q_k = sqrt(4pi/(2k+1)) Y_{kq}

is a ONE-body operator.  In the m-scheme spinor basis its element

    <n kappa_a m_a| V_CF |n' kappa_b m_b>
        = sum_{k,q} B_kq * <n kappa_a| r^k |n' kappa_b>
          * (-1)^{j_a - m_a} (j_a k j_b; -m_a q m_b) <kappa_a||C^k||kappa_b>

connects a bra (kappa_a, m) to a ket (kappa_b, m - q). Odd ranks
connect opposite parities. Nonzero q mixes magnetic substates. The
separate one-body channel (``one_body_m_delta`` in sparse_ci) prevents
repeating the spherical base value for every magnetic substate pair.
For point charges with radial penetration, use :func:`point_charge_matrix`
in place of the interior r^k expansion above.

CONVENTION: ``bkq`` values are Wybourne-style crystal-field parameters
A^q_k expressed in cm^-1 (conversion via ``atomx.constants.HARTREE_CM1``);
the r^k expectation in bohr^k is applied INSIDE the operator, so B_kq are
radial-free.
Values may be complex (general site); a Hermitian set satisfies
B_{k,-q} = (-1)^q conj(B_{kq}).  Provenance: the B_kq supplied here are
INPUTS (DFT-IAM decomposition, literature, or :func:`point_charge_bkq`
for validation) — this module never invents them.

Physics gates (recorded lesson: sign/magnitude gate BEFORE anchor runs;
see tests/test_crystal_field.py):
  G1  radial k=0 == 1 for normalised orbitals (fixes the P=rR measure)
  G2  Hermiticity: cf(ia, ib) == conj(cf(ib, ia))
  G3  per-subshell trace of the CF diagonal == 0 for every k > 0
      (C^k is traceless over a full m set)
  G4  digit-exact vs direct numerical angular quadrature of the spinor
      spherical harmonics (independent path: CG-built Omega, no 3j of
      the operator route)
"""
from __future__ import annotations

from functools import lru_cache
from typing import Dict, Tuple

from atomx.angular.coefficients import reduced_cl_j2
from atomx.angular.csf_hamiltonian import _m2_values, twoj
from atomx.angular.recoupling import l_of_kappa
from atomx.angular.wigner import wigner_3j
from atomx.constants import HARTREE_CM1

__all__ = [
    "build_cf_operator",
    "crystal_field_matrix",
    "point_charge_bkq",
    "point_charge_matrix",
    "rpow_grid",
]

CM_PER_HARTREE = HARTREE_CM1
HARTREE_PER_CM = 1.0 / CM_PER_HARTREE


def rpow_grid(orbitals_dict, bsp_data):
    """Radial moments <a| r^k |b> on the workspace Gauss grid.

    The B-spline P, Q follow the r*R convention (measure dr, cf. the
    Slater cell integrator), so
        <a| r^k |b> = sum_i w_i (P_a P_b + Q_a Q_b)(r_i) r_i^k
    computed from the coefficient representation via the workspace's
    on-grid basis evaluation.  Returns a cached callable.
    """
    import numpy as np

    from atomx.methods.dirac_fock import _eval_bspline_on_grid

    r = np.asarray(bsp_data["gr"]).ravel()
    w = np.asarray(bsp_data["grw"]).ravel()

    @lru_cache(maxsize=None)
    def grid_of(n_kappa):
        P, Q = orbitals_dict[n_kappa]
        Pg = _eval_bspline_on_grid(P, bsp_data, "p")
        Qg = _eval_bspline_on_grid(Q, bsp_data, "q")
        return np.asarray(Pg).ravel(), np.asarray(Qg).ravel()

    @lru_cache(maxsize=None)
    def rpow(a_key, b_key, k):
        Pa, Qa = grid_of(a_key)
        Pb, Qb = grid_of(b_key)
        return np.sum(w * (Pa.conj() * Pb + Qa.conj() * Qb) * r ** k).item()

    return rpow


def _angular(kappa_a, m2a, kappa_b, m2b, k):
    """<kappa_a m_a| C^k_q |kappa_b m_b>, q fixed by m_a - m_b = q."""
    q2 = m2a - m2b
    if q2 % 2:
        return 0.0
    # Parity requires l_a + k + l_b even.
    if (l_of_kappa(kappa_a) + l_of_kappa(kappa_b) + k) % 2:
        return 0.0
    # GRASP/FAC reduced element (reduced_cl_j2): the reduced_C_jj
    # phase differs by (-1)^{j_a+j_b+k} — harmless in the CI's
    # two-vertex products, WRONG for a one-body operator (G4 gate)
    red = reduced_cl_j2(twoj(kappa_a), 2 * k, twoj(kappa_b))
    if red == 0.0:
        return 0.0
    tja, tjb = twoj(kappa_a), twoj(kappa_b)
    t3 = wigner_3j(tja, 2 * k, tjb, -m2a, q2, m2b)
    if t3 == 0.0:
        return 0.0
    phase = -1.0 if ((tja - m2a) // 2) % 2 else 1.0
    return phase * t3 * red


def build_cf_operator(orbitals_dict, bsp_data, Z, ns, bkq, radial=None,
                      hermiticity="warn"):
    """One-body CF element callable over spinor index pairs.

    Parameters
    ----------
    bkq : dict {(k, q): B_kq in cm^-1}
        Even k = 2, 4, 6 for f-f, odd k = 1, 3, 5 for f-d. Values
        may be complex; Hermiticity requires B_{k,-q} = (-1)^q B_{kq}*.
        UNIT HAZARD: these are RADIAL-FREE A_kq.  Literature Wybourne
        B_kq usually INCLUDE <r^k> (B = A <r^k>) — divide it out before
        feeding them here, or r^k is applied twice.
    radial : optional callable ((na,ka), (nb,kb), k) -> <a| r^k |b> in
        bohr^k; when None, integrated on the workspace Gauss grid.
    hermiticity : "warn" (default) / "strict" / "off"
        Build-time check of the B set: a partner B_{k,-q} that is
        missing (common q>0-only input habit) or violates
        B_{k,-q} = (-1)^q B_{kq}* warns in "warn" mode and raises in
        "strict" — a non-Hermitian set silently produces a non-Hermitian
        H otherwise.

    Returns a callable cf(ia, ib) -> element in HARTREE (complex when
    any B is complex) between spinor indices of the shared m-scheme
    spinor layout ((n, kappa, 2m) tuples); consumers adapt it to their
    own index tables via labels.  CI wiring additionally needs a REAL
    set. The dense one-electron path supports complex sites directly.
    """
    import warnings

    import numpy as np

    if hermiticity not in ("off", "warn", "strict"):
        raise ValueError("hermiticity must be off, warn or strict")
    for (k, q), value in bkq.items():
        if not np.isscalar(value) or not np.isfinite(value):
            raise ValueError("expected finite scalar crystal-field coefficients")
        if abs(q) > k:
            raise ValueError(f"B entry ({k},{q}): |q| > k is invalid")
    if hermiticity != "off":
        for (k, q), bval in bkq.items():
            partner = bkq.get((k, -q))
            expect = (-1) ** q * np.conj(bval)
            if partner is None:
                if q != 0:
                    msg = f"B set lacks ({k},{-q}): H will be non-Hermitian"
                    if hermiticity == "strict":
                        raise ValueError(msg)
                    warnings.warn(msg, stacklevel=2)
            elif abs(partner - expect) > 1e-9 * max(1.0, abs(expect)):
                msg = (f"B({k},{-q}) != (-1)^q conj(B({k},{q})): "
                       "H will be non-Hermitian")
                if hermiticity == "strict":
                    raise ValueError(msg)
                warnings.warn(msg, stacklevel=2)

    ext = sorted(orbitals_dict)
    spinors = [(n, k, m2) for (n, k) in ext for m2 in _m2_values(twoj(k))]
    index = {s: i for i, s in enumerate(spinors)}

    rpow = radial if radial is not None else rpow_grid(orbitals_dict,
                                                       bsp_data)

    @lru_cache(maxsize=None)
    def norm_of(n_kappa):
        # same quadrature as rpow (single consistent Gauss-grid measure;
        # dividing by an external _norm_sq mixes two quadrature rules)
        return rpow(n_kappa, n_kappa, 0)

    @lru_cache(maxsize=None)
    def radial_of(a_key, b_key, k):
        """Symmetrically renormalised <a| r^k |b>."""
        n2a, n2b = norm_of(a_key), norm_of(b_key)
        if (not np.isfinite([n2a, n2b]).all() or np.imag(n2a) or np.imag(n2b)
                or np.real(n2a) <= 0 or np.real(n2b) <= 0):
            raise ValueError("expected positive finite orbital norms")
        return rpow(a_key, b_key, k) / np.sqrt(np.real(n2a) * np.real(n2b))

    angular = lru_cache(maxsize=None)(_angular)

    def cf(ia, ib):
        a, b = spinors[ia], spinors[ib]
        q2 = a[2] - b[2]
        if q2 % 2:
            return 0.0
        q = q2 // 2
        total = 0.0
        for (k, kq), bval in bkq.items():
            if kq != q:
                continue        # B lookup keyed by the tensor component
            ang = angular(a[1], a[2], b[1], b[2], k)
            if ang == 0.0:
                continue
            rad = radial_of((a[0], a[1]), (b[0], b[1]), k)
            total += bval * HARTREE_PER_CM * rad * ang
        return total

    cf.spinors = spinors
    cf.index = index
    cf.radial_of = radial_of
    cf.angular = angular
    return cf


def _Y_kq(k, q, theta, phi):
    """Complex spherical harmonic Y_kq (Condon-Shortley), module-level
    for direct test access.  P_k^q via scipy.special.lpmv; the q<0 branch is Y_{k,-q} = (-1)^q conj(Y_{k,q}) — NO
    factorial ratio (the normalisation carries it; keeping both was the
    accidental-cancellation bug the review caught)."""
    from math import factorial, pi, sqrt

    import numpy as np
    from scipy.special import lpmv

    if q < 0:
        return ((-1) ** (-q)) * np.conj(_Y_kq(k, -q, theta, phi))
    pkq = lpmv(q, k, np.cos(theta))
    norm = sqrt((2 * k + 1) / (4 * pi)
                * factorial(k - q) / factorial(k + q))
    return norm * pkq * np.exp(1j * q * phi)


def crystal_field_matrix(cf, spinors):
    """Assemble the complex Hermitian one-body CF matrix on ``spinors``.

    Parameters
    ----------
    cf : callable
        Operator returned by :func:`build_cf_operator`.
    spinors : sequence of (n, kappa, m2)
        Ordered spinor basis labels (twice-m convention). Every requested
        spinor must exist in ``cf.index``; missing spinors raise ``KeyError``
        rather than silently returning zero.

    Returns
    -------
    ndarray of complex128, shape (len(spinors), len(spinors))
        One-body crystal-field matrix in Hartree.
    """
    import numpy as np

    indices = [cf.index[s] for s in spinors]
    n = len(indices)
    if not n or len(set(indices)) != n:
        raise ValueError("expected nonempty, distinct spinors")
    mat = np.zeros((n, n), dtype=np.complex128)
    for i, ia in enumerate(indices):
        for j, ib in enumerate(indices):
            mat[i, j] = cf(ia, ib)
    return _checked_matrix(mat)


def _checked_matrix(mat):
    import numpy as np

    if not np.isfinite(mat).all() or not np.allclose(
            mat, mat.conj().T, atol=1e-14, rtol=1e-11):
        raise ValueError("expected a finite Hermitian crystal field")
    return mat


def point_charge_bkq(charges_coords, r_site, kmax=6, r_inside=None, *,
                     include_odd=False):
    """A^q_k of a point-charge lattice at a site (validation input).

    ELECTRON Hamiltonian convention: the crystal-field operator acting
    on the ELECTRON is V = -phi with phi = sum_i q_i/|R_i - r|, so

        A^q_k = -sqrt(4pi/(2k+1)) sum_i q_i conj(Y_kq(R_i)) / R_i^{k+1}

    (the overall MINUS is the electron charge; entering physical ionic
    charges q_i > 0 gives electron B values directly).

    charges_coords : list of (q_charge, (x, y, z)) in atomic units;
    r_site : the impurity site position;
    kmax : int
        Maximum multipole rank (default 6).
    r_inside : REQUIRED bound on the CF shell radius (bohr).  The
        r^k/R^{k+1} expansion converges only for r < R_min — a charge
        inside the shell silently produces divergent/garbage B, so this
        guard refuses to run without an explicit shell estimate.
    include_odd : bool, optional
        When False (default), return only even ranks ``k = 2, 4, ...``
        (intra-shell crystal field). When True, include odd ranks
        ``k = 1, 3, 5, ...`` needed for opposite-parity mixing (e.g.
        ``4f <-> 5d`` in non-centrosymmetric / chiral complexes).

    Returns {(k, q): B_kq} with complex values in cm^-1 (the B
    convention of :func:`build_cf_operator`; Hermiticity holds by
    construction for real charges).  Closed-form check (gated in the
    test suite): one axial charge q at distance R gives exactly
    A_k^0 = -q/R^{k+1} for every included k (because
    sqrt(4pi/(2k+1)) Y_k0 = P_k and P_k(1) = 1).
    """
    from math import pi, sqrt

    import numpy as np

    if r_inside is None:
        raise ValueError(
            "r_inside (bohr, an upper bound on the CF shell radius, "
            "e.g. ~1 for 4f) is required: the multipole expansion "
            "diverges for charges inside the shell")

    if not np.isfinite(r_inside) or r_inside < 0:
        raise ValueError("r_inside must be finite and nonnegative")
    k_values = range(1, kmax + 1) if include_odd else range(2, kmax + 1, 2)

    bkq: Dict[Tuple[int, int], complex] = {}
    for qc, (dx, dy, dz) in _ligands(charges_coords, r_site):
        R = np.hypot(np.hypot(dx, dy), dz)
        if r_inside >= R:
            raise ValueError(
                f"charge at R={R:.3f} bohr <= r_inside={r_inside}: "
                "multipole expansion invalid (charge inside the shell)")
        theta = np.arccos(dz / R)
        phi = np.arctan2(dy, dx)
        for k in k_values:
            for q in range(-k, k + 1):
                val = -(qc * np.conj(_Y_kq(k, q, theta, phi))
                        / R ** (k + 1))
                val = val * sqrt(4 * pi / (2 * k + 1))
                bkq[(k, q)] = bkq.get((k, q), 0.0) + val
    return {kk: v * CM_PER_HARTREE for kk, v in bkq.items()}


def point_charge_matrix(orbitals_dict, bsp_data, spinors, charges_coords,
                        r_site, *, kmax=6, include_odd=False, order=16,
                        include_monopole=False):
    """Electron crystal field (Ha) with both sides of each ligand included.

    Coordinates are in bohr, charges in units of +e. Unlike the *interior*
    expansion in :func:`point_charge_bkq`, each multipole uses
    min(r,R)^k / max(r,R)^(k+1). The quadrature splits at native knots and
    all ligand radii. Real charges only. The default excludes k=0.
    Set include_monopole to include -sum_i Q_i/max(r,R_i) when not already
    included in the central field. This term is not a constant across
    orbitals that extend beyond a ligand. On-site charges are always
    excluded. No empirical screening.

    The basis consists of distinct (n, kappa, 2m) labels in the given order.
    Both components of each orbital are normalized together on the same
    split grid. As for the angular operator, an orthogonal basis is assumed.
    Include odd ranks for opposite-parity mixing. Increase the Gauss order
    to check convergence for a given radial box and knot sequence.
    """
    import numpy as np

    from atomx.numerics.bspline.evaluate import eval_P, eval_Q

    if not isinstance(order, (int, np.integer)) or order < 2:
        raise ValueError("Gauss order must be an integer >= 2")
    if not isinstance(kmax, (int, np.integer)) or kmax < 0 or isinstance(kmax, bool):
        raise ValueError("kmax must be a nonnegative integer")
    labels = [tuple(s) for s in spinors]
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("expected nonempty, distinct spinors")
    for n, ka, m in labels:
        if (not all(isinstance(i, (int, np.integer)) and not isinstance(i, bool)
                    for i in (n, ka, m))
                or not ka or n <= l_of_kappa(ka) or m not in _m2_values(twoj(ka))):
            raise ValueError(f"invalid spinor {(n, ka, m)}")
    keys = list(dict.fromkeys(s[:2] for s in labels))
    index = {key: i for i, key in enumerate(keys)}
    rows = np.array([index[s[:2]] for s in labels])
    charges, offsets = [], []
    for charge, offset in _ligands(charges_coords, r_site):
        charges.append(charge)
        offsets.append(offset)
    mat = np.zeros((len(labels), len(labels)), dtype=complex)
    for key in keys:
        if key not in orbitals_dict:
            raise KeyError(key)
    if not offsets:
        return mat
    dx, dy, dz = np.array(offsets).T
    radii = np.hypot(np.hypot(dx, dy), dz)
    theta = np.arccos(np.clip(dz / radii, -1., 1.))
    phi = np.arctan2(dy, dx)
    t = bsp_data["t"]
    knots = np.unique(np.r_[t, bsp_data.get("tp", t), radii[radii < t[-1]]])
    x, w = np.polynomial.legendre.leggauss(order)
    step = np.diff(knots) / 2
    r = (knots[:-1, None] + (x + 1) * step[:, None]).ravel()
    weights = np.outer(step, w).ravel()
    values = []
    ns = bsp_data["ns"]
    for key in keys:
        p, q = (np.asarray(c) for c in orbitals_dict[key])
        for c, size in ((p, "nsp"), (q, "nsq")):
            if (c.ndim != 1 or c.size not in (ns, bsp_data.get(size, ns))
                    or not np.isfinite(c).all()):
                raise ValueError(f"invalid B-spline coefficients for {key}")
        values.append([eval_P(p, bsp_data, r), eval_Q(q, bsp_data, r)])
    psi = np.asarray(values)
    norm2 = np.sum(abs(psi)**2 * weights, axis=(1, 2))
    if not np.isfinite(norm2).all() or np.any(norm2 <= 0):
        raise ValueError("invalid orbital norm on the split grid")
    psi = psi / np.sqrt(norm2[:, None, None])
    density = np.einsum("acr,bcr->abr", psi.conj(), psi) * weights
    m2 = np.array([s[2] for s in labels])
    qs = (m2[:, None] - m2) // 2
    max_rank = min(kmax, max(twoj(ka) for _, ka in keys))
    for k in range(0 if include_monopole else 1, max_rank + 1):
        if k % 2 and not include_odd:
            continue
        # Accumulate ligand blocks in the smaller orbital-pair space.
        coeff = np.zeros((len(keys), len(keys), 2*k + 1), dtype=complex)
        for start in range(0, len(radii), 64):
            block = slice(start, start + 64)
            radius = radii[block]
            large = np.maximum(r[:, None], radius)
            kernel = (np.minimum(r[:, None], radius) / large)**k / large
            c_star = np.array([_Y_kq(k, q, theta[block], phi[block]).conj()
                               for q in range(-k, k + 1)]).T
            field = -np.sqrt(4*np.pi/(2*k + 1)) * np.array(charges[block])[:, None] * c_star
            coeff += (density @ kernel) @ field
        i, j = np.nonzero(abs(qs) <= k)
        angular = np.fromiter(
            (_angular(*labels[a][1:], *labels[b][1:], k) for a, b in zip(i, j, strict=True)),
            dtype=float, count=len(i))
        mat[i, j] += angular * coeff[rows[i], rows[j], k + qs[i, j]]
    return _checked_matrix(mat)


def _ligands(charges_coords, r_site):
    """Non-central point charges and displacements in bohr."""
    import numpy as np

    site = np.asarray(r_site)
    if site.shape != (3,) or not np.isrealobj(site) or not np.isfinite(site).all():
        raise ValueError("expected a finite real site vector")
    for charge, xyz in charges_coords:
        vec = np.asarray(xyz)
        if (vec.shape != (3,) or not np.isrealobj(vec) or not np.isfinite(vec).all()
                or not np.isscalar(charge) or not np.isrealobj(charge)
                or not np.isfinite(charge)):
            raise ValueError("expected finite real charges and coordinates")
        if np.any(vec != site) and charge != 0:
            yield float(charge), vec.astype(float) - site
