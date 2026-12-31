"""Point-Coulomb, Feynman gauge. Check the mechanism before scoring the sum."""

import json
from math import gamma

import numpy as np
import pytest
from scipy.special import digamma, hyp2f1

from atomx.properties.transitions import irreducible as q
from docs.nist_causal import irr, irr_mesh, irr_vertex


@pytest.mark.parametrize("z", [32, 60, 92])
def test_reference_projected_response_and_spin(z):
    ze = z * q.ALPHA
    e = np.sqrt(1 - ze * ze)
    r, g, d = q._state(ze, 16384)
    h = np.log(r[-1] / r[0]) / (len(r) - 1)
    dr = h * r
    a, b = q._spin(ze)
    # Analytic response to a change of nuclear charge, including spinor rotation.
    derivative = q._variation(g, dr, -1 / r, np.zeros_like(r), r, ze)
    dg = (e + 0.5) / ze - r - ze / e * (np.log(2 * ze * r) - digamma(2 * e + 1))
    exact = np.outer(dg, [a, b]) + [-b / (2 * e), a / (2 * e)]
    norm = np.sqrt(dr @ (g**2 * np.sum(exact**2, axis=1)))
    assert (
        np.sqrt(dr @ (g**2 * np.sum((exact - derivative) ** 2, axis=1))) < 1e-7 * norm
    )
    assert abs(dr @ (g**2 * (d @ np.array([a, b])))) < 1e-7
    # Residual of the actual scalar and magnetic response by a centered
    # stencil independent of the ordered-integral solver.
    x = g[:, None] * d
    vc, vb = q._fields(ze, e, r, 2 * ze * r)
    vc -= dr @ (g * g * (vc + 2 * ze * vb))
    dx = (
        np.roll(x, 2, axis=0)
        - 8 * np.roll(x, 1, axis=0)
        + 8 * np.roll(x, -1, axis=0)
        - np.roll(x, -2, axis=0)
    ) / (12 * h * r[:, None])
    rx = (e - 1 + ze / r) * x[:, 0] - dx[:, 1] - x[:, 1] / r - g * (a * vc + 2 * b * vb)
    ry = (e + 1 + ze / r) * x[:, 1] + dx[:, 0] - x[:, 0] / r - g * (b * vc + 2 * a * vb)
    assert np.sqrt(dr[6:-6] @ (rx * rx + ry * ry)[6:-6]) < 1e-7


def test_restore_with_inhomogeneous_dirac_equation():
    ze = 92 * q.ALPHA
    e = np.sqrt(1 - ze * ze)
    r, g, d = q._state(ze, 16384)
    dr = np.log(r[-1] / r[0]) / (len(r) - 1) * r
    vc, vb = q._fields(ze, e, r, 2 * ze * r)
    vc -= dr @ (g * g * (vc + 2 * ze * vb))
    unit = q._spin(ze)
    perturb = np.outer(vc, unit) + 2 * np.outer(vb, unit[::-1])
    p = np.geomspace(0.05, 120, 60)
    u, v = q._fourier(r, g, perturb)(np.log(p)).T
    a, b = q._fourier(r, g, d)(np.log(p)).T
    predicted = np.array([(e - 1) * a - p * p * b - u, (e + 1) * b - a - v])
    direct = q._fourier(r, -ze * g / r, d, bias=-0.5)(np.log(p)).T
    np.testing.assert_allclose(predicted, direct, atol=1e-10, rtol=1e-7)


def test_biased_hankel_of_singular_legs():
    # Independent hypergeometric moments of j_0 and j_1 with weight r^(e-1).
    ze = 92 * q.ALPHA
    e = np.sqrt(1 - ze * ze)
    r, g, _ = q._state(ze, 16384)
    a, b = q._spin(ze)
    p = np.geomspace(0.05, 120, 40)
    f = q._fourier(r, g * (ze / r) ** 2, np.tile([a, b], (len(r), 1)), bias=-1.0)(
        np.log(p)
    )
    norm = (
        ze**2
        * np.sqrt(2 / np.pi * (2 * ze) ** (2 * e + 1) / gamma(2 * e + 1))
        * gamma(e)
        / ze**e
    )
    y = -((p / ze) ** 2)
    large = a * hyp2f1(e / 2, (e + 1) / 2, 1.5, y)
    small = b * e / (3 * ze) * hyp2f1((e + 1) / 2, (e + 2) / 2, 2.5, y)
    np.testing.assert_allclose(f, norm * np.c_[large, small], rtol=1e-7, atol=0)


@pytest.mark.parametrize("k", [-1, 1, -4, 6])
def test_two_point_born_and_cauchy_energy_derivatives(k):
    ze = 92 * q.ALPHA
    ene = np.sqrt(1 - ze * ze) + 0.3j
    r, dr, *_ = q.vg._radial(ze, 1400)[0]
    start, stop = 1160, 1167

    def kernel(pair, left, right):
        scale = np.prod(pair[2][start + 1 : stop + 1]) / pair[-1][stop]
        return -np.outer(left[start], right[stop]) * scale

    def direct(x):
        perturbed = q.vg._pair(k, x * ze, ene, r)
        return kernel(perturbed, *perturbed[:2])

    p = q._free_pair(k, ene, r)
    c, d = q._born(p, -ze * dr / r)
    predicted = kernel(p, c, p[1]) + kernel(p, p[0], d)
    h = 1e-5
    np.testing.assert_allclose(
        predicted, (direct(h) - direct(-h)) / (2 * h), atol=1e-6, rtol=0
    )

    circle = 0.025 * np.exp(2j * np.pi * np.arange(12) / 12)
    samples = []
    for z in ene + circle:
        other = q._free_pair(k, z, r)
        samples.append(kernel(other, *other[:2]))
    a = (p[0], *q._derivatives(k, ene, r, p[0]))
    b = (p[1], *q._derivatives(k, ene, r, p[1]))
    for i in range(1, 4):
        reference = np.einsum("k,kij->ij", circle ** (-i), samples) / len(circle)
        actual = sum(kernel(p, a[j], b[i - j]) for j in range(i + 1))
        np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-8)


def test_covariant_zero_and_one_potential_integrals():
    x, wx = q.uv._unit(100)
    rho = np.array([0.06, 0.5, 1 - 1e-8, 1.0, 1 + 1e-7, 9.0])
    logd = np.log(1 + (rho[:, None] - 1) * x)
    exact = [-2 - 4 * (logd @ wx), -0.5 + 2 * (logd @ (wx * x))]
    np.testing.assert_allclose(q._sigma(rho), exact, rtol=0, atol=1e-11)
    yy = q.uv._unit(40, True)
    for t, v, transfer in ((0.3, -0.4, 0.8), (0.75, 0.0, 0.0), (1.6, 1.2, 0.6)):
        args = (t, v, transfer, 0.75, 0.5, -0.6, -1.2, 0.7)
        raw = q.uv._matrix(*args, x, wx, *yy)
        np.testing.assert_allclose(q._coulomb(*args, *yy), raw[::2], rtol=0, atol=1e-11)


def test_live_diagonal_and_response_partial_sum():
    row = q.irreducible_1s2(92, points=900, order=6, cutoff=2, split=8, momentum=24)
    first = np.array(row["partials"])[0]
    np.testing.assert_allclose(first[:, 0], irr.DIAGONAL[1:3], rtol=0, atol=1e-6)
    # This check compares the off-diagonal legs to the refined calculation.
    fine = json.loads(irr_mesh.OUT.read_bytes())["rows"][0]
    np.testing.assert_allclose(
        first[:, 1], np.array(fine["partials"])[0, :2, 1], rtol=0, atol=1e-5
    )
    for kwargs in (
        {"z": 32.5},
        {"z": 31},
        {"z": 92, "split": 11},
        {"z": 92, "cutoff": 1},
    ):
        with pytest.raises(ValueError):
            q.irreducible_1s2(**kwargs)


@pytest.fixture(scope="module")
def report():
    saved = json.loads(irr.OUT.read_bytes())
    assert irr.score() == saved
    return saved["report"]


def test_reject_changed_partials_and_wrong_charge():
    m, v = [json.loads(p.read_bytes()) for p in (irr_mesh.OUT, irr_vertex.OUT)]
    m["rows"][1]["partials"][2][0][1] += 0.01
    with pytest.raises(ValueError, match="restored"):
        irr_mesh.summarize(m["rows"])
    v["rows"]["32"][0]["free"]["z"] = 54
    with pytest.raises(ValueError, match="vertex mesh"):
        irr_vertex.summarize(v["rows"])


def test_ordinary_and_screened_against_distinct_theory_tables(report):
    diagonal = report["diagonal"]
    assert abs(diagonal["total_defect_F"]) < 5e-4
    # One unit in the printed last digit of the separate Table I terms.
    assert max(map(abs, diagonal["partial_defects_F"][1:])) < 1e-6
    nuclei = report["nuclei"]
    assert set(nuclei) == set(map(str, irr.vertex.CHARGES))
    for z, row in nuclei.items():
        assert row["within_table"]
        assert abs(row["F"] - row["reference_F"]) <= (0.0004 if z == "92" else 0.0003)
        if z != "32":
            assert row["converged_steps"]
        assert abs(row["increments"]["vr_angular_eV"]) < 1e-4
        assert abs(row["increments"]["vr_frequency_eV"]) < 1e-4
        assert abs(row["increments"]["irr_angular_eV"]) < 1e-4


@pytest.mark.xfail(
    strict=True, reason="Order 80 zero plus one potential exceeds one printed digit"
)
def test_free_anchor_on_original_grid(report):
    assert abs(report["diagonal"]["partial_defects_F"][0]) < 1e-6


def test_refined_free_anchor():
    # Keep the original reference, tolerance and score. Change only
    # momentum quadrature after the original individual-term failure.
    ze = 92 * q.ALPHA
    _, ward, zero, one = q._momentum(ze, 100, q._state(ze, 16384))
    assert max(abs(ward)) < 1e-5
    total = (zero[0] + one[0]) * np.pi / ze**4
    assert abs(total - irr.DIAGONAL[0]) < 1e-6


@pytest.mark.xfail(strict=True, reason="Z=32 coarse to fine increment exceeds 0.1 meV")
def test_full_joint_mesh_gate(report):
    assert all(row["converged_steps"] for row in report["nuclei"].values())


@pytest.mark.xfail(
    strict=True, reason="Magnetic extension of PWR log moment misses 40 and 92"
)
def test_pwr_log_moment_hypothesis(report):
    for z in irr.vertex.OLD:
        defect = report["nuclei"][str(z)]["convention"]["transformed_difference_eV"]
        assert abs(defect) < 1e-5 * q.HARTREE_EV


def test_ground_and_excited_states_are_kept_separate(report):
    data = report["nuclei"]
    for z in irr.vertex.RR:
        row = data[str(z)]
        exp = row["experiment"]
        assert exp["mixed_eV"] == pytest.approx(exp["external_eV"] + row["residual_eV"])
        assert abs(exp["omitted_irr_pull"]) < 1.0
    # A ground-state-only replacement cancels from every excited-state interval.
    values, _ = irr.qed.se.he_like_levels(np.array(irr.qed.U_TOTAL))
    changed = data["92"]["uranium"]
    for label, idx in irr.qed.LINES.items():
        line = changed["lines"]["lines_eV"][label]
        assert line + changed["replacement_eV"] == pytest.approx(
            values[idx] - values[0], rel=0, abs=1e-9
        )
    # Direct line difference removes the shared ground energy and calibration.
    ex, sx, _ = irr.qed.MEASURED["x"]
    ey, sy, _ = irr.qed.MEASURED["y"]
    residual = values[irr.qed.LINES["x"]] - values[irr.qed.LINES["y"]] - (ex - ey)
    assert changed["xy_interval_defect_eV"] == pytest.approx(residual)
    assert changed["xy_interval_pull"] == pytest.approx(residual / np.hypot(sx, sy))
    assert changed["xy_common_shift_gap_eV"] > 0


@pytest.mark.xfail(
    strict=True,
    reason="Dy recombination difference misses one experimental uncertainty",
)
def test_six_recombination_differences(report):
    assert all(
        abs(report["nuclei"][str(z)]["experiment"]["pull"]) <= 1 for z in irr.vertex.RR
    )


@pytest.mark.xfail(
    strict=True,
    reason="U mixed background fails experimental coverage and external MAE",
)
def test_four_uranium_lines(report):
    data = report["nuclei"]["92"]["uranium"]
    assert data["lines"]["within_1u"] == 4
    assert data["lines"]["mae_eV"] < data["external"]["mae_eV"]
