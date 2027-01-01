"""Independent closure, Kramers transport and thin-film optics tests."""

import json

import numpy as np
import pytest
from scipy.constants import c, e, epsilon_0, m_e
from scipy.integrate import trapezoid
from scipy.linalg import block_diag
from scipy.special import gammaln

from atomx.constants import HARTREE_CM1
from docs.branch_physics import ce_transmit as t
from docs.branch_physics import ce_transmit_mode as mode
from docs.branch_physics import ce_transmit_multi as multi


def test_thermal_fc_and_coordinate_commutator():
    omega = 420.0
    mass = 180000.0
    k = mass * omega**2 / HARTREE_CM1
    g = np.sqrt(2 * 0.7 * k * omega)
    s = 0.7
    v = 25000.0
    strength = 0.1
    for temp in (0.0, 473.0):
        ensemble = t.oscillator(omega, mass, temp, 96)
        r = t.branch(v, 0, g, k, omega, mass, ensemble, (strength, 0.0, 0.0))
        assert r["closure"] < 1e-12
        assert r["center"] == pytest.approx(v, abs=1e-10)
        coth = 1 if not temp else 1 / np.tanh(omega / (2 * t.KT * temp))
        assert r["sigma"] ** 2 == pytest.approx(s * omega**2 * coth, rel=1e-11)
        assert r["weights"].sum() == pytest.approx(strength, abs=1e-12)
        indices = np.rint((r["lines"] - r["zpl"]) / omega).astype(int)
        a = r["weights"] / r["lines"] * v / strength
        if not temp:
            j = indices >= 0
            np.testing.assert_allclose(
                a[j],
                np.exp(-s + indices[j] * np.log(s) - gammaln(indices[j] + 1)),
                atol=1e-13,
                rtol=0,
            )
            assert np.max(a[~j]) == 0
        else:
            for i in range(1, 6):
                assert (a[indices == -i] / a[indices == i]).item() == pytest.approx(
                    np.exp(-i * omega / (t.KT * temp)), rel=1e-10
                )
        # At zero displacement only ±1 lines and a central Condon stick survive.
        r = t.branch(v, 0, 0, k, omega, mass, ensemble, (strength, 0.0, 1.0))
        expected = strength + ensemble[3] + HARTREE_CM1 / (2 * mass * v)
        assert r["weights"].sum() == pytest.approx(expected, abs=1e-12)
        assert np.count_nonzero(r["weights"]) == (3 if temp else 2)
        flip = [
            t.branch(v, 0, g, k, omega, mass, ensemble, (strength, b, 1.0))
            for b in (0.2, -0.2)
        ]
        assert (flip[0]["weights"] - flip[1]["weights"]).sum() == pytest.approx(
            0.8 * g * ensemble[3] / v, abs=1e-13
        )
    with pytest.raises(ValueError, match="Gram"):
        t.branch(v, 0, g, k, omega, mass, ensemble, (0.1, 0.9, 0.1))
    with pytest.raises(ArithmeticError, match="tail"):
        t.oscillator(omega, mass, 473.0, 3)


def test_polar_transport_with_nonreal_rotations():
    rng = np.random.default_rng(283)

    def unitary(n):
        return np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))[0]

    u = unitary(24)
    z = block_diag(*(unitary(2) for _ in range(12)))
    v, cos = mode.align(u, u @ z, np.eye(24))
    np.testing.assert_allclose(v, u, rtol=0, atol=1e-12)
    np.testing.assert_allclose(cos, 1, rtol=0, atol=1e-12)
    with pytest.raises(ArithmeticError):
        mode.align(u, np.roll(u, 2, axis=1), np.eye(24))


def test_positive_frequency_sum_in_si_and_dispersive_sign():
    density = 2.3e26
    x = np.linspace(1.0e4, 4.0e4, 6001)
    lines = [dict(population=1.0, sigma=130.0, center=24000.0, area=0.01 / 24000)]
    chi = t.susceptibility(lines, x, density)
    assert chi.imag.min() >= 0 and chi.real[0] > 0 and chi.real[-1] < 0
    target = (
        0.5
        * np.pi
        * density
        * e**2
        / (m_e * epsilon_0 * (2 * np.pi * 100 * c) ** 2)
        * 0.01
    )
    assert trapezoid(x * chi.imag, x) == pytest.approx(target, rel=1e-7)
    assert t.susceptibility(lines, x * 1000, density)[-1].real == pytest.approx(
        -2 * target / (np.pi * (x[-1] * 1000) ** 2), rel=1e-6, abs=0
    )


def test_phase_average_against_coherent_transfer_matrices():
    wave = 458.5
    n = 1.96 + 0.017j
    base = 1.84 + 1e-6j
    d = 6.5
    thickness = 1.15

    def interface(i, j):
        return np.array([[i + j, i - j], [i - j, i + j]]) / (2 * i)

    def phase(z):
        return np.diag([1 / z, z])

    first = (
        interface(1, n)
        @ phase(np.exp(2j * np.pi * n * d * 1e3 / wave))
        @ interface(n, base)
    )
    z = np.exp(
        -2 * np.pi * base.imag * thickness * 1e6 / wave
        + 2j * np.pi * np.arange(256) / 256
    )
    a = np.array([first @ phase(x) @ interface(base, 1) for x in z])
    observed = t.stack(np.array([wave]), np.array([n]), np.array([base]), d, thickness)
    assert observed["T"][0] == pytest.approx(
        np.mean(abs(1 / a[:, 0, 0]) ** 2), abs=1e-13
    )
    assert observed["R"][0] == pytest.approx(
        np.mean(abs(a[:, 1, 0] / a[:, 0, 0]) ** 2), abs=1e-13
    )
    for index in [1.5, 1.9]:
        r = ((1 - index) / (1 + index)) ** 2
        blank = t.stack(
            np.array([wave]), np.array([1.23 + 0.1j]), np.array([index]), 0.0, 1.0
        )
        assert blank["T"][0] == pytest.approx((1 - r) / (1 + r), abs=1e-13)
        assert abs(blank["A"][0]) < 1e-13
    with pytest.raises(ValueError):
        t.stack(np.array([wave]), np.array([1.8 - 0.03j]), np.array([1.8]), 1.0, 1.0)


def test_no_extrapolation_or_external_rescaling():
    with pytest.raises(ValueError):
        t.index(np.array([601.0]))
    n = t.index(np.array([340.0, 458.5]))
    assert n.real[0] > n.real[1] > 1.8 and np.all(n.imag > 0)
    freq, s = multi.spectral_density()
    assert len(freq) == 433 and np.all(freq > 0)
    assert 5.499 < sum(s) < 5.5 and s.max() < 0.04 * 5.5
    assert (
        multi.moments(473)["sigma_cm1"]
        > multi.moments(295)["sigma_cm1"]
        > multi.moments(0)["sigma_cm1"]
    )


def _report(name):
    return json.loads((t.HERE / f"ce_transmit{name}.json").read_bytes())


def test_archived_state_and_moments():
    cases = _report("_modes")
    report = _report("")
    for key, digest in report["sha256"].items():
        assert t.ce_structure.sha(mode.ce_outer.ROOT / key) == digest
    for size, v in cases["modes"].items():
        obs = json.loads((t.HERE / mode.INPUT[int(size)]).read_bytes())["prediction"][
            "thermal"
        ]
        assert len(v["points"]) == 5 and v["mass_me"] > 0
        assert min(min(row["cos2"]) for row in v["points"]) > 0.5
        for temperature in (77, 295, 473):
            lines = t.resolved(obs, v, temperature)
            a = report["results"][size]["scenarios"][f"condon_{temperature}"]
            assert sum(l["population"] for l in lines[::2]) == pytest.approx(
                1.0, abs=1e-13
            )
            assert (
                max(l["closure"] for l in lines) < 1e-10
                and a["cutoff_delta_cm1"] < 1e-7
            )
            reference = (
                np.array([r["weights"].sum() * r["population"] for r in lines])
                .reshape(7, 2)
                .sum(axis=0)
            )
            np.testing.assert_allclose(a["total_f"], reference, atol=1e-12, rtol=0)
            other = multi.transfer(lines, temperature)
            for r, q in zip(lines, other, strict=True):
                assert r["center"] == q["center"] and r["area"] == q["area"]
                if r["j"] == 1:
                    assert r == q
                else:
                    assert r["sigma"] != q["sigma"]
            for film in a["films"]:
                assert film["A_min"] >= -1e-11 and film["T_min"] > 0
                assert len(film["substrate_blank"]["values"]) == 56
        with pytest.raises(ValueError, match="different optical"):
            t.resolved(dict(obs, lines_cm1=np.array(obs["lines_cm1"]) + 0.02), v, 295.0)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Single-mode finite-temperature film maxima fail the 1% paired gate",
)
def test_room_temperature_two_band_maxima():
    assert all(
        x["substrate_blank"]["inside_one_percent"]
        for v in _report("")["results"].values()
        for x in v["scenarios"]["condon_295"]["films"]
    )


def test_displaced_energy_and_film_replay():
    """Recompute the signed optical density at each original digitized sample."""
    archive = _report("")
    modes = _report("_modes")["modes"]
    assert set(modes) == set(archive["results"]) == {"8", "16"}
    for size, model in modes.items():
        rows = model["points"]
        for result, idx in ((model, 1), (model["coarse"], 3)):
            d = result["step_bohr"]
            assert rows[idx]["q_bohr"] == -d and rows[idx + 1]["q_bohr"] == d
            e = np.asarray([r["potential_Ha"] for r in rows])
            force = ((e[idx] - e[0]) + (e[idx + 1] - e[0])) * HARTREE_CM1 / d**2
            assert force == pytest.approx(result["force_cm1_bohr2"], rel=1e-7)
            slope = (
                np.subtract(rows[idx + 1]["attachment_Ha"], rows[idx]["attachment_Ha"])
                * HARTREE_CM1
                / (2 * d)
            )
            np.testing.assert_allclose(
                slope - slope[0], result["slopes_cm1_bohr"], atol=1e-7, rtol=0
            )
        thermal = json.loads((t.HERE / mode.INPUT[int(size)]).read_bytes())[
            "prediction"
        ]["thermal"]
        case = archive["results"][size]
        nm = np.asarray(case["nm"])
        for key, ht in (("condon_295", False), ("bare_slope_295", True)):
            film = case["scenarios"][key]["films"][1]
            data = t.simulate(thermal, model, 295.0, nm, film["thickness_um"], ht=ht)
            for label, signal in (
                ("air_blank", "air_OD"),
                ("substrate_blank", "relative_OD"),
            ):
                np.testing.assert_allclose(
                    film[label]["values"], data[signal], rtol=1e-9, atol=1e-11
                )
        np.testing.assert_allclose(
            t.bulk(thermal, model, 123, nm, ce_per_formula=0), 0, atol=1e-12
        )
        with pytest.raises(ValueError, match="substitution"):
            t.bulk(thermal, model, 123, nm, ce_per_formula=-0.01)
