"""Frozen-comparison scoring protocol (spectrum-agnostic).

One authoritative implementation of the acceptance protocol used across the
frozen scoreboards (XAS L2,3 first user): compare theory against digitized
experiment under predeclared rules so results are reproducible and
cross-spectrum comparable.

Protocol (identical math to scripts/fp_xas_crosscheck_kyushu.score_against,
from which this was factored):

1. Interpolate experiment onto a 0.02 eV grid over the comparison window.
2. Broaden theory with a Gaussian (default FWHM 0.2 eV) on its native grid.
3. Rigid shift search: the single shift maximizing Pearson r is searched in
   onset_guess +- search eV, where onset_guess comes from the 10%-of-max
   crossing of each side (a convention, fixed here so all spectra use the
   same rule).  Absolute alignment of theory to experiment is therefore a
   stated convention, not a fit of the line shape.
4. Unit-area normalization on the clipped window; report Pearson r, NRMS,
   and any predeclared subwindow metrics.

Spectrum-agnosticism: the window is a plain dataclass; subwindow metrics are
named callables registered per spectrum family (peak positions, branching
ratios, integrals, centroids).  Nothing here knows about L3/L2, K edges, or
any particular element — those live at the call site.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

GRID_STEP = 0.02  # eV, fixed comparison-grid resolution


@dataclass(frozen=True)
class Window:
    """Comparison window and named subwindows (all energies in eV)."""

    lo: float
    hi: float
    sub: dict[str, tuple[float, float]] = field(default_factory=dict)

    def mask(self, grid: np.ndarray, name: str) -> np.ndarray:
        a, b = self.sub[name]
        return (grid >= a) & (grid <= b)


def gaussian(grid: np.ndarray, y: np.ndarray, fwhm: float) -> np.ndarray:
    """Gaussian broadening with FWHM fwhm (same kernel as scripts/fp_xas_score.gaussian:
    5-sigma-plus-one sample radius on the grid's own spacing)."""
    if fwhm <= 0:
        return np.asarray(y).copy()
    dE = float(np.median(np.diff(grid)))
    s = fwhm / 2.3548 / dE
    k = np.arange(-int(5 * s) - 1, int(5 * s) + 2)
    g = np.exp(-0.5 * (k / s) ** 2)
    return np.convolve(y, g / g.sum(), mode="same")


def peak_position(grid: np.ndarray, y: np.ndarray, window: Window, name: str) -> float:
    """Peak position (eV) of y inside subwindow ``name``."""
    m = window.mask(grid, name)
    return float(grid[m][np.argmax(y[m])])


def branch_ratio(grid: np.ndarray, y: np.ndarray, window: Window, name: str) -> float:
    """Area fraction of the clipped, windowed spectrum inside subwindow ``name``."""
    yc = np.clip(y, 0, None)
    m = window.mask(grid, name)
    return float(np.trapezoid(yc[m], grid[m]) / np.trapezoid(yc, grid))


def centroid(grid: np.ndarray, y: np.ndarray, window: Window, name: str) -> float:
    """First moment (eV) of the clipped spectrum inside subwindow ``name``."""
    yc = np.clip(y, 0, None)
    m = window.mask(grid, name)
    return float(np.trapezoid(grid[m] * yc[m], grid[m]) / np.trapezoid(yc[m], grid[m]))


_METRICS = {"peak": peak_position, "branch": branch_ratio, "centroid": centroid}

# A metric request is (report_name, kind, subwindow).
Metric = tuple[str, str, str]


def frozen_score(E_x: np.ndarray, mu_x: np.ndarray, E_th: np.ndarray, mu_th: np.ndarray,
                 window: Window, *, fwhm: float = 0.2, search: float = 5.0,
                 metrics: tuple[Metric, ...] = ()) -> dict:
    """Frozen comparison of one theory curve against one experiment curve.

    Returns shift_eV, pearson_r, nrms, the requested subwindow metrics (as
    ``<name>_exp``/``<name>_th`` pairs), and the normalized comparison curves
    under ``_curves`` (grid, experiment, theory) for plotting.
    """
    grid = np.arange(window.lo, window.hi, GRID_STEP)
    yx = np.interp(grid, E_x, mu_x)
    order = np.argsort(E_th)
    fine = np.arange(np.min(E_th), np.max(E_th), GRID_STEP)
    yt_f = gaussian(fine, np.interp(fine, E_th[order], np.asarray(mu_th)[order]), fwhm)
    onset_t = fine[np.argmax(yt_f >= 0.1 * yt_f.max())]
    onset_x = grid[np.argmax(yx >= 0.1 * yx.max())]
    guess = onset_x - onset_t
    best = (-2.0, guess)
    for sh in guess + np.arange(-search, search, GRID_STEP):
        cand = np.interp(grid, fine + sh, yt_f, left=0.0, right=0.0)
        if cand.std() == 0:
            continue
        rr = float(np.corrcoef(yx, cand)[0, 1])
        if rr > best[0]:
            best = (rr, sh)
    shift = float(best[1])
    yt = np.interp(grid, fine + shift, yt_f, left=0.0, right=0.0)

    a = yx / np.trapezoid(np.clip(yx, 0, None), grid)
    b = yt / np.trapezoid(np.clip(yt, 0, None), grid)
    out = {"shift_eV": round(shift, 3),
           "pearson_r": round(float(np.corrcoef(a, b)[0, 1]), 4),
           "nrms": round(float(np.sqrt(np.mean((a - b) ** 2)) / a.max()), 4)}
    for entry in metrics:
        if len(entry) != 3:
            raise ValueError(f"metric entries must be (name, kind, sub), got {entry!r}")
        name, kind, sub = entry
        if kind not in _METRICS:
            raise ValueError(f"unknown metric kind {kind!r}; known: {sorted(_METRICS)}")
        if sub not in window.sub:
            raise KeyError(f"subwindow {sub!r} not in window.sub")
        out[f"{name}_exp"] = round(_METRICS[kind](grid, a, window, sub), 4)
        out[f"{name}_th"] = round(_METRICS[kind](grid, b, window, sub), 4)
    out["_curves"] = (grid, a, b)
    return out
