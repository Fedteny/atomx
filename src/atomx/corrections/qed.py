"""QED corrections: vacuum polarization (Uehling) and self-energy.

Both computed perturbatively from converged DHF orbitals.

Vacuum polarization
-------------------
``V_VP(r) = -(2Zα)/(3π) I(2cr) / r`` with the Uehling kernel

    ``I(x) = ∫_1^∞ e^{-xt} (1 + 1/(2t²)) √(t²-1)/t² dt``

for a point nucleus.  ``I`` is **not** ``K_1``: K_1 is only the large-x
asymptote up to an O(1) factor, and using it inflates ``V_VP`` by a
factor rising to 160 at small x (see :func:`_uehling_kernel`).  The
kernel is tabulated once by adaptive quadrature and evaluated by a
spline in ``log I``; relative accuracy is verified against
``scipy.integrate.quad`` in ``tests/test_qed_uehling.py``.
Higher-order vacuum-polarization (Wichmann–Kroll) is handled by
:func:`compute_wk_vp_energy` — the FMN (1990) approximation ported from
QEDMOD v7 ``wk.f`` by default, the historic Flambaum–Ginges fit available
as ``method="flambaum_ginges"``.  Källén–Sabry two-loop VP (order
``α(Zα)`` beyond Uehling) is provided by :func:`compute_ks_vp_energy`;
its kernel is the exact spectral-density integral (Källén & Sabry 1955),
NOT the Fullerton–Rinker rational fit used by GRASP92 — the FR fit is
kept as a regression anchor only.

Self-energy
-----------
Dispatched through :mod:`atomx.corrections.qedmod`, which supports
multiple interchangeable backends:

    * ``"auto"`` (default) — Mohr/MSS for Z <= 36, Indelicato for Z >= 37.
    * ``"mohr"`` / ``"mss"`` — tabulated Mohr F(Zα), the previous atomx
      implementation.  Matches earlier results bit-for-bit.
    * ``"indelicato"`` — FAC/Indelicato-Mohr high-Z K/L-shell table.
    * ``"welton"`` — closed-form Welton estimate using |ψ(0)|².  Extends
      coverage to every (n, κ = ±1) orbital at ~25 % accuracy.
    * ``"flambaum_ginges"`` — local radiative potential (stub).
    * ``"shabaev"`` — full Shabaev–Tupitsyn–Yerokhin QEDMOD operator
      (semi-local + non-local projector), tabulated for Z = 3..120.

See :mod:`atomx.corrections.qedmod` for details and references.
"""

from functools import lru_cache

import numpy as np
from scipy.special import k1 as bessel_k1

from atomx.constants import ALPHA, C
from atomx.corrections.qedmod import get_backend

# ---------------------------------------------------------------------------
# Vacuum Polarization (Uehling potential, 2nd order)
# ---------------------------------------------------------------------------

#: Upper end of the tabulated Uehling kernel.  ``I(80) ≈ 4e-37`` and the
#: prefactor supplies another ``1/r``, so everything beyond this is far
#: below double-precision relevance for any atomic orbital; the
#: large-``x`` branch below is used instead of the table there.
_UEHLING_X_MAX = 80.0

#: Lower end of the tabulated kernel.  ``x = 2 c r``, so this corresponds
#: to ``r ≈ 4e-11`` Bohr — eight decades below the innermost knot of any
#: grid the package builds.
_UEHLING_X_MIN = 1.0e-10


def _uehling_integrand(t, x):
    """Uehling kernel integrand ``e^{-xt}(1 + 1/(2t²))√(t²-1)/t²``."""
    return np.exp(-x * t) * (1.0 + 0.5 / (t * t)) * np.sqrt(t * t - 1.0) / (t * t)


def _uehling_I_exact(x):
    """Reference ``I(x)`` by adaptive quadrature (used to build the table)."""
    from scipy.integrate import quad

    value, _err = quad(
        _uehling_integrand, 1.0, np.inf, args=(float(x),),
        epsabs=1e-300, epsrel=1e-13, limit=200,
    )
    return value


@lru_cache(maxsize=1)
def _uehling_kernel_spline():
    """Cached cubic spline of ``log I(x) + x`` against ``log x``.

    ``I`` falls from ``≈ 23`` at ``x = 1e-10`` to ``≈ 4e-37`` at
    ``x = 80``, i.e. over 37 decades.  Splining ``log I`` directly would
    need a very fine grid at large ``x`` (there ``log I ≈ −x``, unit
    slope); factoring out the exponential leaves
    ``g(u) = log I(e^u) + e^u``, which varies only from ``≈ 3.1`` to
    ``≈ −31`` across the whole range and is smooth in ``u = log x``, so
    ~900 nodes give near machine precision everywhere.

    Building the table costs ~0.5 s once per process.
    """
    from scipy.interpolate import CubicSpline

    log_x = np.linspace(np.log(_UEHLING_X_MIN), np.log(_UEHLING_X_MAX), 900)
    xs = np.exp(log_x)
    vals = np.array([_uehling_I_exact(x) for x in xs])
    if not np.all(np.isfinite(vals)) or np.any(vals <= 0.0):
        raise RuntimeError("Uehling kernel table failed to build")
    return CubicSpline(log_x, np.log(vals) + xs)


def _uehling_kernel(x):
    """Uehling kernel ``I(x)`` for ``x = 2cr`` (scalar or ndarray).

    ``I`` is the Bickley–Naylor combination
    ``(1 + x²/12)K_0 − x(5/6 + x²/12)K_1 + x(3/4 + x²/12)Ki_1``; here it
    is evaluated from a spline table validated against
    ``scipy.integrate.quad`` (see ``tests/test_qed_uehling.py``).

    Below ``x = _UEHLING_X_MIN`` the kernel is extrapolated from the
    table's innermost node; ``I`` varies only logarithmically there and
    the ``1/r`` prefactor drives the potential to zero, so the
    extrapolation error is physically irrelevant.  Above
    ``x = _UEHLING_X_MAX`` the leading large-``x`` behaviour
    ``I(x) → (3/2)K_1(x)/x`` is used (``I < 1e-37`` there).
    """
    x_arr = np.asarray(x, dtype=float)
    scalar = x_arr.ndim == 0
    xf = np.atleast_1d(x_arr).astype(float)

    out = np.zeros_like(xf)
    big = xf > _UEHLING_X_MAX
    mid = ~big

    if np.any(mid):
        spline = _uehling_kernel_spline()
        xm = np.clip(xf[mid], _UEHLING_X_MIN, _UEHLING_X_MAX)
        out[mid] = np.exp(spline(np.log(xm)) - xm)
    if np.any(big):
        xb = xf[big]
        out[big] = 1.5 * bessel_k1(xb) / xb

    return float(out[0]) if scalar else out


def uehling_potential(r, Z):
    """Uehling vacuum polarization potential V_VP(r) for a point nucleus.

    ``V_VP(r) = -(2Zα)/(3π) · I(2cr) / r``

    where ``c = 1/α ≈ 137.036`` and ``I`` is the Uehling kernel
    (see :func:`_uehling_kernel`).

    Parameters
    ----------
    r : float or ndarray
        Radial distance in Bohr.
    Z : int
        Nuclear charge.

    Returns
    -------
    V : float or ndarray
        VP potential in Hartree.

    Notes
    -----
    The kernel is *positive*, so ``V_VP`` is attractive (it increases the
    binding).  Its range is the (reduced) Compton scale
    ``1/(2c) ≈ 0.0036`` Bohr; beyond ``r ≳ 0.3`` Bohr the potential is
    below ``1e-30`` Ha.
    """
    r_arr = np.asarray(r, dtype=float)
    prefactor = -2.0 * Z * ALPHA / (3.0 * np.pi)
    x = 2.0 * C * r_arr

    with np.errstate(divide="ignore", invalid="ignore"):
        V = prefactor * _uehling_kernel(x) / r_arr

    if r_arr.ndim == 0:
        return float(V) if r_arr > 0 else 0.0
    V = np.asarray(V, dtype=float)
    V[r_arr <= 0] = 0.0
    return V


# ---------------------------------------------------------------------------
# Vacuum Polarization (Källén–Sabry two-loop)
# ---------------------------------------------------------------------------
#
# Same spectral machinery as the Uehling term, one loop order up:
#
#     V_KS(r) = -(2Zα)/(3π) · (α/π) · I_KS(2cr) / r
#
#     I_KS(x) = ∫_0^1 dv e^{-x/√(1-v²)} F_KS(v)
#
# where F_KS(v) = F_irr(v) + F_red(v) is the exact Källén–Sabry two-loop
# spectral weight (electron loop), transcribed verbatim from
# Karshenboim–Ivanov–Korzinin, arXiv:1311.5784, Eqs. (9)–(10):
#
#     F_irr(v) = f(v)/(1-v²),   f(v) = v · {KIK Eq. (10) braces}
#     F_red(v) = -(1/6) v²(1-v²/3)/(1-v²)
#                · {16 - 6v² + 3v(3-v²) ln((1-v)/(1+v))}
#
# (KIK's printed ρ_{1·1} carries -(1/9)(α/π)²; against the prefactor above
# the reducible weight is -(1/6) relative to the irreducible (α/π) factor.)
#
# The kernel is FINITE at x = 0: F_KS(v) opens linearly in v (the ln²x
# structure of the Fullerton–Rinker small-x branch is a fit artifact of
# their rational approximation and fails below x ~ 1e-4; the exact
# spectral integral gives I_KS(0) = ∫F_KS dv ≈ 93.0719).  GRASP92's VAC4
# uses the FR rational fit (PRA 13, 1283 (1976)); here the exact spectral
# function is integrated, which keeps the physics-first standard of the
# Uehling term.  Validated jointly against the muonic-hydrogen 2P–2S
# shift (irr 1.25298 + red 0.25495 = 1.50814 meV; Laporta–Jentschura
# arXiv:2403.07127 Eq. (74), Borie 2012) — see
# tests/test_qed_kallen_sabry.py.

#: Tabulation range shared with the Uehling kernel: the two-loop kernel
#: falls off at least as fast, so the same cutovers apply.
_KS_X_MAX = 80.0
_KS_X_MIN = 1.0e-10


def _li2(w):
    """Dilogarithm ``Li_2(w)`` for real ``w < 1`` (``scipy.spence(1-w)``)."""
    from scipy.special import spence

    return spence(1.0 - w)


def _ks_spectral(v):
    """Källén–Sabry two-loop spectral weight ``F_KS(v)``, 0 <= v < 1.

    Returns the sum ``F_irr(v) + F_red(v)`` with the overall
    ``(α/π)`` folded into the potential prefactor, so that

        ``V_KS(r) = -(2Zα)/(3π)(α/π) ∫_0^1 dv F_KS(v) e^{-λr} / r``,
        ``λ = 2m_e c / √(1-v²)``.

    ``F_irr(v) = f(v)/(1-v²)`` is the irreducible (proper) two-loop VP
    spectral weight, ``f(v) = v × {…}`` the braces of
    Karshenboim–Ivanov–Korzinin, arXiv:1311.5784, Eq. (10):

        braces = (3-v²)(1+v²)[Li₂(-w) + 2Li₂(w)
                    + ln((1+v)/(1-v)) (3/2 ln((1+v)/2) - ln v)]
               + (11/16 (3-v²)(1+v²) + v⁴/4) ln((1+v)/(1-v))
               + 3/2 v(3-v²) ln((1-v²)/4) - 2v(3-v²) ln v
               + 3/8 v(5-3v²),        w = (1-v)/(1+v).

    ``F_red(v)`` is the reducible (iterated one-loop) weight, KIK
    Eq. (9) recast against the same prefactor:

        F_red(v) = -(1/6) v²(1-v²/3)/(1-v²)
                   · {16 - 6v² + 3v(3-v²) ln((1-v)/(1+v))}.

    Near v = 0 the weight opens linearly, ``F_KS → (3π²/4) v``, so the
    kernel integral is finite at x = 0.  Cross-validated against
    Laporta–Jentschura (arXiv:2403.07127, Eq. (58)): their
    ``Im Π_R^(2)(q²) = (α²/π) g(v)`` satisfies
    ``F_irr(v) = 3v g(v)/(1-v²)`` identically, and the joint kernel
    reproduces the muonic-hydrogen 2P–2S shift
    ``irr 1.25298 + red 0.25495 = 1.50814 meV``.

    Both pieces diverge integrably like ``1/(1-v)`` as v → 1; callers
    that integrate over v should use the ``v = tanh u`` substitution
    (see :func:`_ks_I_exact`), under which ``F_KS(tanh u)(1-v²)`` is
    smooth on ``u ∈ [0, ∞)``.
    """
    v = np.asarray(v, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = (1.0 - v) / (1.0 + v)
        lp = np.log((1.0 + v) / (1.0 - v))  # ln((1+v)/(1-v)) >= 0
        braces = (
            (3.0 - v * v) * (1.0 + v * v)
            * (_li2(-w) + 2.0 * _li2(w)
               + lp * (1.5 * np.log((1.0 + v) / 2.0) - np.log(v)))
            + (11.0 / 16.0 * (3.0 - v * v) * (1.0 + v * v) + v**4 / 4.0) * lp
            + 1.5 * v * (3.0 - v * v) * np.log((1.0 - v * v) / 4.0)
            - 2.0 * v * (3.0 - v * v) * np.log(v)
            + (3.0 / 8.0) * v * (5.0 - 3.0 * v * v)
        )
        f_irr = v * braces / (1.0 - v * v)
        f_red = -(1.0 / 6.0) * v * v * (1.0 - v * v / 3.0) / (1.0 - v * v) * (
            16.0 - 6.0 * v * v
            + 3.0 * v * (3.0 - v * v) * np.log((1.0 - v) / (1.0 + v))
        )
        out = f_irr + f_red
    if out.ndim == 0:
        return float(out)
    return out


def _ks_I_exact(x):
    """Reference ``I_KS(x)`` by adaptive quadrature of the defining integral.

    Uses the substitution ``v = tanh(u)``, which maps the logarithmic
    singularities ``ln((1+v)/(1-v)) = 2u`` and the exponential cutoffs to
    a smooth integrand on a finite ``u`` interval.
    """
    from scipy.integrate import quad

    def integrand(u, x):
        v = np.tanh(u)
        jac = 1.0 - v * v
        return np.exp(-x / np.sqrt(1.0 - v * v)) * _ks_spectral(v) * jac

    # u_max = 12 maps v to 1 - 2.5e-11; the sech^2 jacobian has already
    # killed the integrand by then for any x >= 0.
    value, _err = quad(
        integrand, 0.0, 12.0, args=(float(x),),
        epsabs=1e-300, epsrel=1e-12, limit=200,
    )
    return value


@lru_cache(maxsize=1)
def _ks_kernel_spline():
    """Cached cubic spline of ``log I_KS(x) + x`` against ``log x``."""
    from scipy.interpolate import CubicSpline

    log_x = np.linspace(np.log(_KS_X_MIN), np.log(_KS_X_MAX), 900)
    xs = np.exp(log_x)
    vals = np.array([_ks_I_exact(x) for x in xs])
    if not np.all(np.isfinite(vals)) or np.any(vals <= 0.0):
        raise RuntimeError("Kallen-Sabry kernel table failed to build")
    return CubicSpline(log_x, np.log(vals) + xs)


def _ks_kernel(x):
    """Källén–Sabry kernel ``I_KS(x)`` for ``x = 2cr`` (scalar or ndarray)."""
    x_arr = np.asarray(x, dtype=float)
    scalar = x_arr.ndim == 0
    xf = np.atleast_1d(x_arr).astype(float)

    out = np.zeros_like(xf)
    big = xf > _KS_X_MAX
    mid = ~big

    if np.any(mid):
        spline = _ks_kernel_spline()
        xm = np.clip(xf[mid], _KS_X_MIN, _KS_X_MAX)
        out[mid] = np.exp(spline(np.log(xm)) - xm)
    if np.any(big):
        # Rare tail (r > 0.3 Bohr): the kernel is below 1e-30 of its peak
        # and still falling like e^{-x}; evaluate the defining quadrature
        # directly.  Beyond x ~ 700, e^{-x} underflows double precision and
        # the potential is exactly zero in this arithmetic.
        for i in np.nonzero(big)[0]:
            x = float(xf[i])
            out[i] = _ks_I_exact(x) if x < 700.0 else 0.0

    return float(out[0]) if scalar else out


def kallen_sabry_potential(r, Z):
    """Källén–Sabry two-loop vacuum polarization potential, point nucleus.

    ``V_KS(r) = -(2Zα)/(3π)(α/π) · I_KS(2cr) / r``

    Attractive, like the Uehling term; the extra ``α/π`` makes it
    ~10⁻³ of E_VP for electronic atoms at any Z (a few eV only for
    superheavy H-like ions).  Declared coverage: point nucleus, electron
    loop only — finite-nuclear-size and muonic-loop variants are not
    provided.

    Parameters
    ----------
    r : float or ndarray
        Radial distance in Bohr.
    Z : int
        Nuclear charge.

    Returns
    -------
    V : float or ndarray
        KS potential in Hartree.
    """
    r_arr = np.asarray(r, dtype=float)
    prefactor = -2.0 * Z * ALPHA / (3.0 * np.pi) * (ALPHA / np.pi)
    x = 2.0 * C * r_arr

    with np.errstate(divide="ignore", invalid="ignore"):
        V = prefactor * _ks_kernel(x) / r_arr

    if r_arr.ndim == 0:
        return float(V) if r_arr > 0 else 0.0
    V = np.asarray(V, dtype=float)
    V[r_arr <= 0] = 0.0
    return V


def compute_ks_vp_energy(orbitals, bsp_data, Z):
    """Källén–Sabry two-loop vacuum polarization energy correction.

    E_KS = Σ_a q_a * <a | V_KS | a>

    Returns
    -------
    E_KS : float (Hartree)
    """
    return _short_range_expectation(
        orbitals, bsp_data, lambda r: kallen_sabry_potential(r, Z))


#: Dense auxiliary log-grid used to integrate nuclear-range kernels
#: against B-spline orbitals.  25k points over 9 decades ≈ 2800 points
#: per decade — trapezoid error < 1e-6 relative on the Uehling folding
#: (checked against a 400k-point evaluation).
_DENSE_KERNEL_POINTS = 25_000
_DENSE_KERNEL_R_MIN = 1.0e-9


def short_range_radial_matrix(orbitals, bsp_data, V_of_r, *, diagonal_only=False):
    """Full <a|V|b> matrix for ``(P,Q,kappa)`` orbitals and local V(r).

    The Uehling kernel ``I(2cr)/r`` lives on the Compton scale
    ``r ≲ 1/(2c) ≈ 0.004`` Bohr and behaves like ``log(r)/r`` toward the
    origin; the SCF basis' own Gauss nodes under-resolve it whenever the
    innermost knots are wide on that scale (He physics grid: 8e-3
    relative error on E_VP).  For B-spline workspaces we therefore
    evaluate the spline expansion EXACTLY on a dense auxiliary log grid
    and integrate there.  Radial-grid (shooting) workspaces keep their
    native ``sum(f · difr)`` sum — Salvat's SGRID is exponentially dense
    at the origin and self-converged to ~1e-7 on this integral.
    """
    from atomx.numerics.radial_workspace import (
        eval_orbital_pair,
        is_grid_workspace,
        workspace_arrays,
    )

    if not orbitals:
        return np.zeros(0) if diagonal_only else np.zeros((0, 0))
    gr, grw = workspace_arrays(bsp_data)
    if is_grid_workspace(bsp_data) or "t" not in bsp_data:
        values = []
        for P, Q, _kappa in orbitals:
            fP, fQ = eval_orbital_pair(P, Q, bsp_data)
            values.append((fP.ravel(), fQ.ravel()))
        return _local_radial_contraction(
            orbitals, values, (grw * V_of_r(gr)).ravel(), diagonal_only)

    # B-spline flavour: exact spline evaluation on a dense log grid.
    from scipy.interpolate import BSpline

    t = np.asarray(bsp_data["t"], dtype=float)
    tp = np.asarray(bsp_data.get("tp", t), dtype=float)
    ks = bsp_data["ks"]
    ksp = bsp_data.get("ksp", ks)
    ksq = bsp_data.get("ksq", ks)
    nsp = bsp_data.get("nsp", bsp_data["ns"])
    nsq = bsp_data.get("nsq", bsp_data["ns"])

    r = np.geomspace(_DENSE_KERNEL_R_MIN, float(t[-1]),
                     _DENSE_KERNEL_POINTS)
    w = np.empty_like(r)
    w[1:-1] = 0.5 * (r[2:] - r[:-2])
    w[0] = 0.5 * (r[1] - r[0])
    w[-1] = 0.5 * (r[-1] - r[-2])
    values = []
    for P, Q, _kappa in orbitals:
        splP = BSpline(tp, np.asarray(P[:nsp], dtype=float), ksp - 1,
                       extrapolate=False)
        splQ = BSpline(t, np.asarray(Q[:nsq], dtype=float), ksq - 1,
                       extrapolate=False)
        fP = np.nan_to_num(splP(r))
        fQ = np.nan_to_num(splQ(r))
        values.append((fP, fQ))
    return _local_radial_contraction(orbitals, values, w * V_of_r(r), diagonal_only)


def _local_radial_contraction(orbitals, values, weights, diagonal_only):
    p = np.asarray([pq[0] for pq in values])
    q = np.asarray([pq[1] for pq in values])
    if diagonal_only:
        return np.sum(weights * (p*p + q*q), axis=1)
    matrix = (p * weights) @ p.T + (q * weights) @ q.T
    kappas = np.asarray([orb[2] for orb in orbitals])
    matrix[kappas[:, None] != kappas[None, :]] = 0.0
    return 0.5 * (matrix + matrix.T)


def _short_range_expectation(orbitals, bsp_data, V_of_r):
    """Occupation-weighted diagonal for a determinant or incoherent ensemble."""
    diagonal = short_range_radial_matrix(
        [(p, q, k) for p, q, _, k, _ in orbitals], bsp_data, V_of_r, diagonal_only=True)
    return float(np.dot([occ for _, _, occ, _, _ in orbitals], diagonal))


def compute_vp_energy(orbitals, bsp_data, Z):
    """Compute vacuum polarization energy correction.

    E_VP = Σ_a q_a * <a | V_VP | a>
         = Σ_a q_a * ∫ [P_a(r)^2 + Q_a(r)^2] * V_VP(r) dr

    Parameters
    ----------
    orbitals : list of (P, Q, occ, kappa, label) tuples
    bsp_data : dict
        B-spline workspace, or a radial-grid workspace from
        :func:`atomx.numerics.radial_workspace.make_grid_workspace`
        (in which case ``P``/``Q`` are grid arrays).
    Z : int

    Returns
    -------
    E_VP : float (Hartree)
    """
    return _short_range_expectation(
        orbitals, bsp_data, lambda r: uehling_potential(r, Z))


# ---------------------------------------------------------------------------
# Self-Energy (dispatched through the qedmod backend registry)
# ---------------------------------------------------------------------------

DEFAULT_SE_METHOD = "auto"


def resolve_se_method(method: str, Z: int) -> str:
    """Resolve user-facing QED backend aliases and the high-Z auto policy."""
    if method == "auto":
        return "mohr" if Z <= 36 else "indelicato"
    if method == "mss":
        return "mohr"
    return method


def self_energy_radial_matrix(orbitals, Z, bsp_data, *, method=DEFAULT_SE_METHOD):
    """Matrix for (P,Q,kappa,label) orbitals; diagonal fallback for table models.

    Untabulated Mohr/Indelicato orbitals warn when a leading Zα estimate
    replaces tabulated F(Zα). A finite matrix is not a QED accuracy bound.
    """
    backend = get_backend(resolve_se_method(method, Z))
    matrix_builder = getattr(backend, "radial_matrix", None)
    if callable(matrix_builder):
        return matrix_builder([(p, q, k) for p, q, k, _ in orbitals], bsp_data, Z)
    diagonal = [backend.compute([(p, q, 1., k, label)], bsp_data, Z).E_SE
                for p, q, k, label in orbitals]
    return np.diag(diagonal)


def compute_se_energy(orbitals, Z, bsp_data=None, *, method=DEFAULT_SE_METHOD):
    """Compute the self-energy correction through a pluggable backend.

    Parameters
    ----------
    orbitals : list of (P, Q, occ, kappa, label) tuples
    Z : int
    bsp_data : dict, optional
        B-spline workspace.  Required by backends that evaluate orbitals
        on the radial grid (mohr overlap ratio, welton, ...).
    method : str
        Backend name.  One of :func:`atomx.corrections.qedmod.available_backends`.
        Default ``"auto"`` chooses Mohr for Z<=36 and Indelicato otherwise;
        these share the same tables and analytic fallback. Untabulated
        orbitals emit a warning rather than implying precision QED.

    Returns
    -------
    float
        Total self-energy in Hartree (summed over orbitals and weighted
        by occupation).

    See Also
    --------
    atomx.corrections.qedmod : detailed backend documentation.
    """
    resolved_method = resolve_se_method(method, Z)
    backend = get_backend(resolved_method)
    result = backend.compute(orbitals, bsp_data, Z)
    return result.E_SE


# ---------------------------------------------------------------------------
# Combined QED corrections
# ---------------------------------------------------------------------------

def compute_wk_vp_energy(orbitals, bsp_data, Z, *, method="fmn"):
    """Wichmann–Kroll higher-order vacuum-polarization energy contribution.

    ``method="fmn"`` (default) uses the Fainshtein–Manakov–Nekipelov
    analytic approximation (J. Phys. B 23, 559 (1990)) ported faithfully
    from QEDMOD v7 ``wk.f`` — the standard higher-order VP used in
    precision atomic structure:

        V_WK(r) = c² · u_wk(c·r)   (repulsive, opposite sign to Uehling)

    ``method="flambaum_ginges"`` keeps the historic simplified closed-form
    fit of Flambaum–Ginges (PRA 72, 052115, 2005), eq. 12:

        V_WK(r) = +(4α/9π) · (Z/r) · 0.092 Z²α² / (1 + (1.62·c·r)⁴)

    The two agree to within a factor ~2 over Z = 10..92 (characterisation
    measured 2026-12-25); FMN is the physics-first default.

    Returns
    -------
    float
        E_WK = Σ_a q_a · ⟨a | V_WK | a⟩  in Hartree.  Typically ≪ E_VP
        (Uehling); it is a ~1 % correction for Z > 80 and negligible for
        light atoms.
    """
    if method == "fmn":
        from atomx.corrections.qedmod.wk import V_wichmann_kroll_fmn
        potential = lambda r: V_wichmann_kroll_fmn(r, Z)  # noqa: E731
    elif method == "flambaum_ginges":
        from atomx.corrections.qedmod.flambaum_ginges import V_wichmann_kroll
        potential = lambda r: V_wichmann_kroll(r, Z)  # noqa: E731
    else:
        raise ValueError(
            f"unknown WK method {method!r}; expected 'fmn' or "
            "'flambaum_ginges'")
    return _short_range_expectation(orbitals, bsp_data, potential)


def compute_qed_corrections(
    orbitals, bsp_data, Z,
    *,
    se_method=DEFAULT_SE_METHOD,
    include_wichmann_kroll=False,
    include_vp=True,
    wk_method="fmn",
    include_kallen_sabry=False,
):
    """Compute all QED corrections (VP + SE), optionally with higher-order VP.

    Parameters
    ----------
    orbitals : list of (P, Q, occ, kappa, label) tuples
    bsp_data : dict
    Z : int
    se_method : str, keyword-only
        Self-energy backend.  Default ``"mohr"`` (atomx ≤ 0.2 behaviour).
        See :mod:`atomx.corrections.qedmod` for alternatives. ``None``
        disables self-energy.
    include_vp : bool, keyword-only
        Include the Uehling term (default True), independently of SE/WK.
    include_wichmann_kroll : bool, keyword-only
        When ``True``, add the Wichmann–Kroll higher-order VP term to the
        VP budget and return it as the extra key ``E_WK`` in the result
        dict.  Default ``False``.
    wk_method : str, keyword-only
        ``"fmn"`` (default) — Fainshtein–Manakov–Nekipelov analytic
        approximation (J. Phys. B 23, 559 (1990)), faithful QEDMOD v7
        ``wk.f`` port.  ``"flambaum_ginges"`` — the historic simplified
        FG fit.  Only consulted when ``include_wichmann_kroll`` is set.
    include_kallen_sabry : bool, keyword-only
        When ``True``, add the Källén–Sabry two-loop VP term (exact
        spectral-density kernel; Källén & Sabry 1955) and return it as
        the extra key ``E_KS``.  Default ``False`` — at any Z it is
        ~10⁻³ of the Uehling term for electronic atoms.

    Returns
    -------
    dict with ``E_QED_total`` and only the enabled component keys:
    ``E_VP``, ``E_SE``/``se_method``, ``E_WK``, and ``E_KS``.
    """
    result = {}
    total = 0.0
    if include_vp:
        result["E_VP"] = compute_vp_energy(orbitals, bsp_data, Z)
        total += result["E_VP"]
    if se_method is not None:
        resolved_se_method = resolve_se_method(se_method, Z)
        result["E_SE"] = compute_se_energy(
            orbitals, Z, bsp_data=bsp_data, method=resolved_se_method)
        result["se_method"] = resolved_se_method
        result["qed_backend"] = se_method
        total += result["E_SE"]
    if include_wichmann_kroll:
        E_WK = compute_wk_vp_energy(orbitals, bsp_data, Z, method=wk_method)
        result["E_WK"] = E_WK
        result["wk_method"] = wk_method
        total += E_WK
    if include_kallen_sabry:
        E_KS = compute_ks_vp_energy(orbitals, bsp_data, Z)
        result["E_KS"] = E_KS
        total += E_KS

    result["E_QED_total"] = total
    return result
