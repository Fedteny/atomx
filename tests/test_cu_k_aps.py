"""Synthetic APS reduction checks. No raw XDI data or FEFF required."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.interpolate import LSQUnivariateSpline

from scripts import cu_k_aps as aps


def xdi(sign=1):
    header = """# Column.1: energy eV
# Column.2: itrans
# Column.3: i0
# Element.symbol: Cu
# Element.edge: K
# Sample.temperature: room temperature
# Facility.Name: APS
# Beamline.Name: 13-ID-E
# ScanParameters.E0: 8979.000
"""
    return (
        header
        + "".join(
            f"{e} {2 * np.exp(-sign * int(e > 8979))} 1\n" for e in range(8969, 8990)
        )
    ).encode()


def test_transmission_sign_and_channel_order():
    e, mu, edge = aps.transmission(xdi())
    assert edge == 8979
    np.testing.assert_allclose(mu, -np.log(2) + (e > edge))
    with pytest.raises(ValueError, match="absorption edge"):
        aps.transmission(xdi(-1))
    with pytest.raises(ValueError, match="channel order"):
        aps.transmission(xdi().replace(b"itrans", b"i0"))
    with pytest.raises(ValueError, match="positive intensities"):
        aps.transmission(xdi().replace(b"8969 2.0", b"8969 0.0"))


def test_digest_before_loading(tmp_path):
    changed = tmp_path / "xasnorm.py"
    changed.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed input"):
        aps._verified(changed, aps.REDUCER)


@pytest.mark.parametrize("bad", [None, "pre_step", "background_step", "fallback"])
def test_spline_and_k_squared_before_interpolation(bad):
    k = np.linspace(0.5, 12, 120)
    e = np.r_[0.0, k**2 / 0.2624682843]
    mu = np.r_[0.0, 2 + 0.1 * np.sin(3 * k)]
    k = np.sqrt(0.2624682843 * e[1:])
    # Eight interior knots from the fixed rbkg and span, distinct from a
    # polynomial fallback. This spectrum is deliberately off the scoring grid.
    spline = LSQUnivariateSpline(k, mu[1:], np.linspace(0.5, 12, 10)[1:-1])(k)
    chi = (mu[1:] - spline) / 2
    pre = dict(
        e0=0.0,
        edge_step=1 if bad == "pre_step" else 2,
        post_line=np.full_like(mu, 2.0),
        pre_line=np.zeros_like(mu),
    )
    bg = dict(
        e0=0.0,
        edge_step=1 if bad == "background_step" else 2,
        k=k,
        mu0=np.r_[0, spline],
        chik=k**2 * chi,
    )
    if bad == "fallback":
        bg["mu0"] = np.polyval(np.polyfit(e, mu, 5), e)
    reducer = SimpleNamespace(
        pre_edge=lambda *a, **kw: pre, background=lambda *a, **kw: bg
    )
    if bad:
        with pytest.raises(ValueError, match="step|spline"):
            aps.reduce_scan(reducer, e, mu, 0.0)
    else:
        target, info = aps.reduce_scan(reducer, e, mu, 0.0)
        grid = aps.protocol.GRID
        np.testing.assert_array_equal(target, np.interp(grid, k, k**2 * chi))
        assert not np.allclose(target, grid**2 * np.interp(grid, k, chi))
        assert info["interior_knots"] == 8


def test_strict_signed_scores_without_rescaling():
    k = aps.protocol.GRID
    chi = np.sin(k)
    curves = {"same": chi, "wrong_sign": -chi, "scaled": 2 * chi, aps.FEFF: chi}
    result = aps.compare(curves, k**2 * chi)
    assert result["scores"]["wrong_sign"]["R"] == pytest.approx(4.0)
    assert result["scores"]["scaled"]["R"] == pytest.approx(1.0)
    assert not any(result["wins_both"].values())
