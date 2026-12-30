"""Exact signed amplitudes, thermal populations and immutable angular data."""

import numpy as np
import pytest

from scripts import tier2_rixs as t

cs = t.cs


@pytest.fixture(scope="module")
def model():
    return t.atomx_model()


def test_all_signed_energies_and_channels(model):
    st, h, dipole, nc = model
    kh = cs.prepare_core_kh(h, st, dipole, ns=10)
    i, n = nc == 6, nc == 5
    ei, vi = np.linalg.eigh(h[np.ix_(i, i)])
    en, vn = np.linalg.eigh(h[np.ix_(n, n)])
    st = np.asarray(st)
    ops = {
        q: cs._one_body_sparse(
            st[i], st[n], [(a, b, v) for (a, b, c), v in dipole.items() if c == q]
        )
        for q in "zyLR"
    }
    np.testing.assert_array_equal(kh.weights, [1 / 3] * 3 + [0] * 42)
    for a, b in t.CHANNELS:
        # Same gauge, original determinant-basis order, one energy at a time.
        tf = ops[b] @ vi
        seen = np.zeros((3, len(t.INC)), int)
        for g, sl, amp in kh.amplitudes(t.INC, a, b, block_size=64):
            src = vn.conj().T @ (ops[a] @ vi[:, g])
            ref = []
            for w in t.INC[sl]:
                den = w - (en - ei[g]) + 0.3j
                ref.append(tf.conj().T @ (vn @ (src / den)))
            seen[g, sl] += 1
            np.testing.assert_allclose(amp, ref, atol=1e-11, rtol=0)
        np.testing.assert_array_equal(seen, 1)


def test_thermal_tail_and_noncontiguous_axes(model):
    st, h, d, _ = model
    # Deliberately populate the full spectrum; no thermal threshold.
    temp = 7300.0
    kh = cs.prepare_core_kh(h, st, d, ns=10, temperature=temp)
    assert np.count_nonzero(kh.weights) == 45
    e, w, count = cs.xas_sticks_blocked(
        h, st, d, ns=10, qs=("L",), temperature=temp, weight_min=0
    )
    assert count == 45
    x, y = kh.xas_sticks("L")
    np.testing.assert_allclose(x, e, atol=1e-11, rtol=0)
    np.testing.assert_allclose(y, w, atol=1e-14, rtol=0)
    inc = t.INC[80:55:-4]
    loss = t.LOSS[::13]
    ref = []
    for omega in inc:
        f, weights, n = cs.xes_sticks_blocked(
            h,
            st,
            d,
            omega,
            ns=10,
            q_in="L",
            q_out="R",
            gamma=0.41,
            temperature=temp,
            weight_min=0,
        )
        ref.append(t.lorentz(loss, f, weights, 0.19))
        assert n == 45
    for block in (1, 4, 64):
        data = kh.rixs_map(
            inc, loss, "L", "R", gamma=0.41, loss_hwhm=0.19, block_size=block
        )
        np.testing.assert_allclose(data, ref, atol=1e-14, rtol=1e-10)


def test_cache_ownership_and_new_inputs(model):
    st, h, d, _ = model
    same, mixed = cs._gaunt_tables()
    for m in (same, same[1], same[2], mixed):
        with pytest.raises(TypeError):
            m[next(iter(m))] = 0
    dd = t.ed_dmft.coulomb_cubic(t.P["dd"])
    fresh = t.ed_dmft.coulomb_cubic({**t.P["dd"], "F2": 0.0})
    assert not np.allclose(dd, fresh)
    fresh[:] = 0
    np.testing.assert_array_equal(dd, t.ed_dmft.coulomb_cubic(t.P["dd"]))
    kh = cs.prepare_core_kh(h, st, d, ns=10)
    for values in (kh.weights, kh.initial_eV, kh.intermediate_eV, kh.transitions["z"]):
        with pytest.raises(ValueError):
            values.setflags(write=True)
    with pytest.raises(TypeError):
        kh.transitions["z"] = 0
    new = cs.prepare_core_kh(h, st, {k: 2 * v for k, v in d.items()}, ns=10)
    np.testing.assert_allclose(new.transitions["z"], 2 * kh.transitions["z"])


def test_invalid_sectors_terms_and_broadening(model):
    st, h, d, nc = model
    with pytest.raises(ValueError, match="unique"):
        cs.prepare_core_kh(h, [st[0]] * len(st), d, ns=10)
    with pytest.raises(ValueError, match="absorption"):
        cs.prepare_core_kh(h, st, cs.dipole_tensor(), ns=10)
    bad = h.copy()
    bad[np.ix_(nc == 5, nc == 6)] = 0.01
    with pytest.raises(ValueError, match="block"):
        cs.prepare_core_kh(bad, st, d, ns=10)
    with pytest.raises(ValueError, match="temperature"):
        cs.prepare_core_kh(h, st, d, ns=10, temperature=-1)
    kh = cs.prepare_core_kh(h, st, d, ns=10)
    for option in (
        {"block_size": 0},
        {"block_size": 1.5},
        {"gamma": np.nan},
        {"loss_hwhm": 0},
    ):
        with pytest.raises(ValueError):
            kh.rixs_map([847], [1], "z", "L", **option)
    with pytest.raises(KeyError):
        kh.rixs_map([847], [1], "z", "missing")
