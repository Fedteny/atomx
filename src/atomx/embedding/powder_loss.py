"""Longitudinal bulk loss of randomly oriented uniaxial crystallites."""

import numpy as np


def uniaxial_powder_loss(epsilon_ab, epsilon_c, *, order=32):
    r"""Average the electrostatic loss of individual crystallites over directions.

    Supply the two *complex relative permittivities* including the vacuum
    term, evaluated on the same 1-D positive-frequency grid. A passive
    medium has nonnegative imaginary parts. For the cosine u of the angle
    between momentum transfer and the c axis, the dimensionless result is

    .. math::

        \int_0^1 -\mathrm{Im}\left[\frac{1}{
          (1-u^2)\varepsilon_{ab} + u^2\varepsilon_c}\right]du.

    This is a bulk, long-wavelength, incoherent powder average, excluding
    finite-q dispersion, surface scattering and transverse fields. No beam
    factor, texture, interface mixing rule or additional broadening is applied.
    Check Gauss-Legendre order convergence for the actual tensor, especially
    near weakly damped longitudinal resonances. Singular lossless directions
    require an explicit damping model.
    """
    ab, c = map(np.asarray, (epsilon_ab, epsilon_c))
    if (
        ab.ndim != 1
        or not ab.size
        or ab.shape != c.shape
        or any(
            x.dtype.kind not in "fuic" or not np.isfinite(x).all() or (x.imag < 0).any()
            for x in (ab, c)
        )
    ):
        raise ValueError("expected two passive finite permittivities on the same grid")
    if type(order) is not int or not 2 <= order <= 128:
        raise ValueError("expected a Gauss-Legendre order in [2,128]")
    ab, c = ab.astype(complex, copy=False), c.astype(complex, copy=False)
    lossless = (ab.imag == 0) & (c.imag == 0)
    if np.any((ab == 0) | (c == 0) | (lossless & ((ab.real < 0) != (c.real < 0)))):
        raise ValueError("singular lossless longitudinal direction")
    nodes, weights = np.polynomial.legendre.leggauss(order)
    strength = np.zeros(ab.shape)
    for u, w in zip((nodes + 1) / 2, weights / 2, strict=True):
        strength -= w * np.reciprocal((1 - u * u) * ab + (u * u) * c).imag
    if not np.isfinite(strength).all():
        raise ArithmeticError("nonfinite powder loss")
    return strength
