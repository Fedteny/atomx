"""N2 response controls, including negative results on the fixed Fig. 3 scans."""

import numpy as np
import pytest
from scipy.integrate import quad

from atomx.embedding.vibronic import morse_bound_states
from docs.branch_physics import rixs_n2 as r


@pytest.mark.parametrize(
    "re,we,xe,vmax",
    [
        (1.09768, 0.29242, 0.00178, 26),
        (1.1641, 0.23608, 0.00214, 26),
        # Last level approaches dissociation from below, with a long tail.
        (1.0, 0.19500000001, 0.005, 19),
        (1.0, 0.2, 0.005, 0),
    ],
)
def test_morse_recurrence_retains_signed_states(re, we, xe, vmax):
    args = np.linspace(0.4, 3.6, 1601), 14.003074 / 2, re, we, xe, vmax
    energies, reference = morse_bound_states(*args)
    levels, psi = morse_bound_states(*args, method="recurrence")
    np.testing.assert_array_equal(levels, energies)
    np.testing.assert_allclose(psi, reference, rtol=2e-12, atol=1e-12)
    if vmax == 19:
        np.testing.assert_allclose(psi[-1], reference[-1], rtol=1e-8, atol=1e-14)


def test_morse_recurrence_rejects_unsafe_seed():
    args = (7.0, 1.0, 0.2, 0.005, 19)
    # The direct highest state survives, although the seed would underflow.
    _, ref = morse_bound_states([15.0], *args)
    assert ref[0, 0] == 0 and ref[-1, 0] > 0
    with pytest.raises(FloatingPointError, match="seed"):
        morse_bound_states([15.0], *args, method="recurrence")
    with pytest.raises(ValueError, match="finite grid"):
        morse_bound_states([np.nan], *args, method="recurrence")
    with pytest.raises(ValueError, match="not bound"):
        morse_bound_states([1.0], 7.0, 1.0, 0.2, 0.005, 20, method="recurrence")
    with pytest.raises(ValueError, match="method"):
        morse_bound_states([1.0], *args, method="unknown")


@pytest.mark.parametrize("coherent", [False, True])
@pytest.mark.parametrize("grid", [(1601, 20, 32), (3201, 26, 64)])
def test_n2_full_maps_match_direct_evaluation(coherent, grid):
    x, _ = r.read_data()
    args = x, coherent, *grid
    fast = r.predict(*args, accelerated=True)
    np.testing.assert_allclose(fast, r.predict(*args), rtol=1e-11, atol=1e-11)


def test_thick_transfer_integrates_depth_at_actual_photon_energies():
    ec = np.array([0.0, 0.2318])
    amp = np.array([0.6, -0.8])
    shifts = np.array([0.01, -0.02])
    det = 0.47 + shifts
    loss = np.array([0.0, 0.28886])
    weight = r._thick_limit(det, loss, ec, amp)

    def mu(e):
        return sum(
            abs(a / (e - level + 0.0575j)) ** 2
            for a, level in zip(amp, ec, strict=True)
        )

    incoming, outgoing = np.sin(np.deg2rad([45.0, 40.0]))
    for i, j in np.ndindex(weight.shape):
        a = mu(det[i]) / incoming
        b = mu(det[i] - loss[j]) / outgoing
        depth, _ = quad(lambda t, mu: np.exp(-t * mu), 0, np.inf, args=(a + b,))
        assert weight[i, j] == pytest.approx(depth / incoming, rel=1e-10)


def test_n2_elastic_reference_and_fixed_observations():
    rows = r.response_score()
    baseline = r.score()
    assert set(rows) == {
        f"{limit}_{axis}"
        for limit in ("thin", "thick")
        for axis in ("nominal", "pre", "post")
    }
    for row in rows.values():
        assert row["samples_per_scan"] == 105 and row["samples_off_elastic"] == 92
        assert row["max_delta_r_refined"] < 1e-6
        for p, q in zip(row["peaks"], baseline["peaks"], strict=True):
            assert all(p[key] == q[key] for key in ("incident_eV", "v", "measured_eV"))
    for method in ("coherent", "two_step"):
        key = method + "_r"
        np.testing.assert_allclose(
            rows["thin_nominal"][key], baseline[key], atol=1e-12, rtol=0
        )

    # Independent monochromator scan of the elastic channel around 401.35 eV.
    # A positive shift of incident energy moves the line to *lower* loss.
    at = rows["thick_pre"]
    _, ec, amp, *_ = r._paths(True, 1601, 20, 32, None, False)
    delta = np.linspace(-0.020, 0.020, 4001)
    g = np.exp(-4 * np.log(2) * (delta / 0.070) ** 2)
    intermediate = amp / ((0.47 + delta[:, None]) - ec + 0.0575j)
    total = (abs(intermediate) ** 2).sum(axis=1)
    for method, line in (
        ("coherent", abs(intermediate @ amp) ** 2),
        ("two_step", abs(intermediate) ** 2 @ abs(amp) ** 2),
    ):
        maximum = delta[np.argmax(line * g / total)]
        assert at[method + "_elastic_origin_meV"][1] == pytest.approx(
            -1000 * maximum, abs=0.006
        )
    assert at["peak_mae_meV"]["coherent_eV"] < at["peak_mae_meV"]["two_step_eV"]
