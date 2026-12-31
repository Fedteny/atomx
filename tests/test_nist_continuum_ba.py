"""Check the actual pole and the angular sources apart from archived lines."""

import numpy as np
import pytest

from atomx.constants import C_SQ, C
from atomx.properties.transitions import open_poles as op
from docs.nist_continuum import ba, score
from docs.nist_p0 import compare


@pytest.mark.parametrize("offset", [0.0, 1e-14, -3e-8, 0.5])
def test_surface_at_and_near_an_interior_pole(offset):
    rng = np.random.default_rng(572)
    energy = np.array([-2 * C_SQ - 0.3, -1.1, 0.15, 1.2, 2.0])
    v = np.linalg.qr(rng.normal(size=(7, 5)))[0]
    t = v[3].copy()
    block = op.OpenBlock(2, 7.0, energy, v, t, 0.0, 0.0, 0.0)
    src = rng.normal(size=(7, 3))
    threshold = 1.2 + offset
    p, q = op.dirac_coulomb_outgoing(threshold, 2, 0, 7.0)
    flux = C * q / p - 1 / 7.0
    a = v.T @ src
    z = np.trace(
        a.T @ np.linalg.solve(np.diag(energy - threshold) - flux * np.outer(t, t), a)
    )
    sea = a[0] @ a[0] / (energy[0] - threshold)
    np.testing.assert_allclose(
        block.evaluate(threshold, src),
        [z.real - sea, 2 * z.imag, sea],
        rtol=1e-11,
        atol=1e-12,
    )
    for bad in (src[:, 0], src[:, :0], src.astype(complex)):
        with pytest.raises(ValueError):
            block.evaluate(threshold, bad)


def test_signed_interference_and_pauli():
    rng = np.random.default_rng(1843)
    vec = rng.normal(size=31)
    d = {k: rng.normal(size=len(vec)) for k in (0, 2)}
    x = {k: rng.normal(size=len(vec)) for k in (0, 2)}

    def weights(v, y, same):
        return ba.cp.se._weights(
            -2,
            -2,
            -2,
            -2,
            {k: vec @ a for k, a in v.items()},
            {k: vec @ a for k, a in y.items()},
            same,
        )

    for same, y in ((False, x), (True, d)):
        a = op.coupled_sources(-2, -2, -2, -2, d, y, same)
        assert a.shape == (len(vec), 2 if same else 4)
        assert np.sum((vec @ a) ** 2) == pytest.approx(weights(d, y, same), abs=1e-11)
    assert (
        abs(weights(d, x, False) - weights(d, {k: -a for k, a in x.items()}, False))
        > 1e-3
    )
    bad = op.coupled_sources(1, 1, -1, 2, {1: vec}, {1: vec}, True)
    assert bad.shape == (len(vec), 0)
    with pytest.raises(ValueError):
        op.coupled_sources(-1, 1, -1, 2, d, x, True)


def test_ba_all_open_channels():
    data = compare.read(ba.HERE / "ba.json")
    r = score.replay("ba", data)
    assert r["numerical_pass"]
    assert len(r["predictions_eV"]) == 5
    assert max(c["max_pv_error_eV"] for c in r["controls"].values()) < 1e-3
    d = data["cases"]["Ba"]["fine"]
    assert [len(d["rows"][h]) for h in ["M1", "L2", "L3"]] == [206, 318, 390]
    d["rows"]["M1"].pop()
    with pytest.raises(ValueError, match="partial waves"):
        score.existing(data["cases"])


@pytest.mark.xfail(
    strict=True,
    reason="Open-boundary LM absolute energies remain worse than Theory and the box",
)
def test_lm_physical_goal():
    r = score.replay("ba", compare.read(ba.HERE / "ba.json"))
    assert r["numerical_pass"] and r["beats"]["NIST"] and r["beats"]["box"]
