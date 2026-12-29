"""Frozen-score protocol gates: XAS-harness parity and spectrum-agnosticism.

Anchors:
- frozen_score must reproduce scripts/fp_xas_crosscheck_kyushu.score_against
  numbers on identical curves (same rigid-shift search, Gaussian kernel,
  normalization; the XAS harness is the reference implementation).
- The same protocol must run on a non-L2,3 window (e.g. a K-edge-shaped
  single white line) with generic subwindow metrics, proving the harness
  generalizes beyond its first spectrum family.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atomx.frozen_score import Window, frozen_score
from scripts.fp_xas_crosscheck_kyushu import score_against

# Same NiO window shape as WINDOWS["NiO"] (lo/hi/split/l3/l2); defined here
# to keep the generic module free of scripts imports.
_W_NIO = {"lo": 845.0, "hi": 885.0, "split": 868.5,
          "l3": (845.0, 868.5), "l2": (868.5, 885.0)}
_W_NIO_GEN = Window(lo=845.0, hi=885.0,
                    sub={"l3": (845.0, 868.5), "l2": (868.5, 885.0)})


def _synthetic_pair(seed: int, shift_true: float = 1.7, noise: float = 0.0):
    """Synthetic 'experiment' = two white lines + step; 'theory' = shifted copy."""
    rng = np.random.default_rng(seed)
    E = np.arange(840.0, 890.0, 0.05)
    y = (2.0 * np.exp(-0.5 * ((E - 852.5) / 1.1) ** 2)
         + 1.2 * np.exp(-0.5 * ((E - 855.8) / 0.9) ** 2)
         + 1.0 * np.exp(-0.5 * ((E - 873.0) / 1.4) ** 2)
         + 0.35 * np.arctan((E - 848.0) / 2.0))
    y += noise * rng.normal(size=y.shape)
    return (E, y), (E + shift_true, y.copy())


def test_parity_with_kyushu_harness():
    """Identical curves -> identical metrics (r, shift, nrms, branching, split)."""
    (ex, yx), (eth, yth) = _synthetic_pair(7)
    ref = score_against(ex, yx, eth, yth, _W_NIO)
    got = frozen_score(ex, yx, eth, yth, _W_NIO_GEN,
                       metrics=(("L2p", "peak", "l2"), ("brL3", "branch", "l3")))
    assert got["shift_eV"] == pytest.approx(ref["shift_eV"], abs=0.06)  # grid search ties
    assert got["pearson_r"] == pytest.approx(ref["pearson_r"], abs=2e-4)
    assert got["nrms"] == pytest.approx(ref["nrms"], abs=2e-4)
    assert got["L2p_th"] == pytest.approx(ref["L2_minus_L3_th"] + ref["_curves"][0][
        np.argmax(ref["_curves"][1][(ref["_curves"][0] >= _W_NIO["l3"][0])
                                    & (ref["_curves"][0] <= _W_NIO["l3"][1])])], abs=0.05)
    assert got["brL3_exp"] == pytest.approx(ref["branching_exp"], abs=2e-4)
    assert got["brL3_th"] == pytest.approx(ref["branching_th"], abs=2e-4)


def test_generic_window_single_white_line():
    """Non-L2,3 window (K-edge-like) with peak/branch metrics runs and scores."""
    E = np.arange(4900.0, 5000.0, 0.1)
    y = 3.0 * np.exp(-0.5 * ((E - 4965.0) / 1.8) ** 2) + 0.1
    eth = E + 2.3
    w = Window(lo=4940.0, hi=4990.0, sub={"wl": (4950.0, 4985.0)})
    out = frozen_score(E, y, eth, y.copy(), w, fwhm=0.5, search=6.0,
                       metrics=(("wl_peak", "peak", "wl"), ("wl_area", "branch", "wl")))
    assert out["pearson_r"] > 0.999          # same shape up to a rigid shift
    assert abs(out["shift_eV"] + 2.3) < 0.15  # theory sits +2.3 eV -> shift back down
    assert abs(out["wl_peak_exp"] - 4965.0) < 0.2
    assert abs(out["wl_peak_th"] - 4965.0) < 0.2
    assert 0.9 < out["wl_area_exp"] <= 1.0


def test_unknown_metric_and_subwindow_rejected():
    (ex, yx), (eth, yth) = _synthetic_pair(5)
    with pytest.raises(ValueError, match="unknown metric kind"):
        frozen_score(ex, yx, eth, yth, _W_NIO_GEN, metrics=(("x", "nope", "l3"),))
    with pytest.raises(KeyError, match="not in window.sub"):
        frozen_score(ex, yx, eth, yth, _W_NIO_GEN, metrics=(("x", "peak", "nope"),))


def test_shape_mismatch_scores_low():
    """Different line shapes must NOT score high (gate the gate itself)."""
    E = np.arange(840.0, 890.0, 0.05)
    yx = 2.0 * np.exp(-0.5 * ((E - 852.5) / 1.1) ** 2) + 1.0 * np.exp(-0.5 * ((E - 873.0) / 1.4) ** 2)
    yth = 2.2 * np.exp(-0.5 * ((E - 860.0) / 3.5) ** 2)   # one broad wrong peak
    out = frozen_score(E, yx, E, yth, _W_NIO_GEN)
    assert out["pearson_r"] < 0.9
