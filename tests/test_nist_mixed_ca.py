"""Ca radiative widths, shared channels, signs and partial-lifetime replay."""

import json

import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.linalg import expm

from atomx.angular.csf_hamiltonian import csf_signature, nonorthogonal_tensor_terms
from atomx.config.csf import enumerate_jj_csfs
from atomx.properties.transitions import kl_lifetime as lt
from atomx.properties.transitions.angular import angular_eL, angular_mL
from atomx.properties.transitions.kl_satellites import density
from docs.nist_mixed import ca


def states(name, j):
    return [csf_signature(c) for c in enumerate_jj_csfs(name) if c.total_J2 == j]


def test_high_rank_angular_and_selection():
    f = lt.expand(states("2p1", 3))
    i = lt.expand(states("3d1", 5))
    co = lt.multipoles(f, i, ["E1", "M2", "E3", "M4"], lambda *_: 1.0)
    for name, terms in co.items():
        expected = (angular_eL if name[0] == "E" else angular_mL)(-3, -2, int(name[1]))
        assert expected != 0
        assert terms[(2, -2), (3, -3)][0, 0] == pytest.approx(expected, abs=1e-13)
    assert ca.allowed("K1", "L3") == ["E1", "M2"]
    assert ca.allowed("K1", "T1") == ["M1"]
    assert ca.allowed("L5", "M11") == ["M3"]
    assert ca.allowed("L3", "V5") == ["E1", "M2", "E3", "M4"]
    with pytest.raises(ValueError, match="forbidden"):
        lt.multipoles(f, i, ["E5"], lambda *_: 1.0)


def test_signed_radial_cofactors_across_multiple_ranks():
    f = states("1s1 2s1 2p1", 3)
    i = states("1s1 2p2", 3)

    def overlap(a, b):
        return (
            (1.0 if a == b else 0.0)
            if a[1] != -1
            else ((0.8, 0.6), (-0.6, 0.8))[a[0] - 1][b[0] - 1]
        )

    co = lt.multipoles(lt.expand(f), lt.expand(i), ["E1", "M2", "E3"], overlap)
    for name, entries in co.items():
        rank = int(name[1])
        factor = angular_eL if name.startswith("E") else angular_mL
        for j, b in enumerate(f):
            for k, a in enumerate(i):
                expected = {
                    (x, y): val * factor(y[1], x[1], rank)
                    for x, y, val in nonorthogonal_tensor_terms(b, a, rank, overlap)
                }
                for pair in set(expected) | set(entries):
                    actual = entries[pair][j, k] if pair in entries else 0.0
                    assert actual == pytest.approx(expected.get(pair, 0.0), abs=1e-12)


def test_both_decay_matrices_against_time_domain():
    from scipy.integrate import quad_vec

    upper = np.array([3.1, 3.2])
    lower = np.array([1.4, 1.7])
    d = np.array([[0.25, 0.14], [0.2, 0.32]])
    # Unobserved decay and D†D add in the same state basis.
    g0 = 0.6 * np.eye(2)
    g = g0 + d.T @ d
    h = np.array([[0.28, -0.14], [-0.14, 0.25]])
    a, b = lt.decay(upper, g), lt.decay(lower, h)
    rho = np.diag([0.8, 0.2])
    x = lt.integrated_population(upper, g, rho)

    def population(t):
        y = expm(-a * t)
        return y @ rho @ y.conj().T

    direct = quad_vec(population, 0, 120, epsabs=1e-11)[0]
    assert np.allclose(x, direct, rtol=1e-9, atol=1e-12)
    z, r = lt.poles(a, b, x, d)
    assert abs(r.imag).max() > 1e-4
    assert r.sum() + np.trace(g0 @ x) == pytest.approx(1.0)
    frequencies = np.array([1.2, 1.5, 1.7, 2.0])

    def correlation(t):
        y = d @ expm(-a * t) @ direct @ d.T @ expm(-b.conj().T * t)
        return (np.exp(1j * frequencies * t) * np.trace(y)).real / np.pi

    check = quad_vec(correlation, 0, 120, epsabs=1e-11)[0]
    assert np.allclose(density(frequencies, z, r), check, rtol=1e-9, atol=1e-10)
    assert min(check) > 0


def test_dark_and_bright_superpositions():
    # Antisymmetric and symmetric superpositions have the same populations.
    d = np.array([[0.5, 0.5]])
    g = np.eye(2) * 0.25 + d.T @ d
    for sign, want in ((1, 2 / 3), (-1, 0.0)):
        rho = np.array([[1.0, sign], [sign, 1.0]]) / 2
        x = lt.integrated_population([2.0, 2.0], g, rho)
        z, r = lt.poles(lt.decay([2.0, 2.0], g), lt.decay([0.0], [[0.0]]), x, d)
        assert r.sum() == pytest.approx(want, abs=1e-12)
        assert np.all(z.imag < 0)


def test_unphysical_inputs_fail_closed():
    with pytest.raises(ValueError, match="normalize"):
        lt.integrated_population([2.0], [[1.0]], [[2.0]])
    with pytest.raises(ValueError, match="invalid width"):
        lt.integrated_population([2.0, 2.0], [[1.0, 2.0], [2.0, 1.0]], np.eye(2) / 2)
    with pytest.raises(ValueError, match="non-emissive"):
        lt.poles(lt.decay([1.0], [[0.5]]), lt.decay([2.0], [[0.0]]), [[2.0]], [[1.0]])
    with pytest.raises(ValueError, match="Hermitian"):
        lt.decay([1.0, 2.0], [[0.5, 0.2], [0.0, 0.4]])


@pytest.fixture(scope="module")
def archive():
    return json.loads((ca.HERE / "ca.json").read_text())


def test_identity_and_old_lifetime_replay(archive):
    assert archive["sources"] == ca.sources()
    assert archive["observations"] == ca.observations()
    assert archive["report"] == ca.score(archive["cases"])
    assert archive["timing"]["rss_upper_MiB"] < 8192
    old = ca.previous()
    for ns, d in archive["cases"].items():
        assert d["prior_replay_eV"] < 1e-6 and d["radial_error"] < 1e-8
        assert len({x["grid_sha256"] for x in d["states"].values()}) == 1
        for h in ("K", "L2", "L3", "neutral"):
            assert (
                d["states"][h]["spinor_sha256"]
                == old["cases"][ns]["states"][h]["spinor_sha256"]
            )
        for h, label in ca.LABELS.items():
            occ = d["states"][h]["occupation"]
            ref = dict(d["states"]["neutral"]["occupation"])
            ref[label] -= 1
            assert occ == ref
        partial = old["cases"][ns]["spaces"]["3"]["partial_lifetime"]
        assert d["spectra"]["partial"]["yield_integral"] == pytest.approx(
            partial["yield_integral"], abs=1e-9
        )
        for model in d["spectra"].values():
            assert model["sylvester_relative"] < 1e-8
            assert model["auger"] + sum(model["areas"].values()) == pytest.approx(
                1.0, abs=1e-9
            )
            assert min(model["areas"].values()) >= -1e-15
    assert archive["report"]["numerical"]


def test_all_channel_traces_and_spectral_areas(archive):
    case = archive["cases"]["200"]
    full = case["spectra"]["full"]
    matrices = full["rate_matrices"]
    assert len(matrices) == case["branches"]
    expected = {
        f"{a}-{b}-{m}"
        for a in ca.UPPER
        for b in case["sizes"]
        for m in ca.allowed(a, b)
    }
    assert matrices.keys() == expected and len(expected) == 217
    assert all(d["nonzero"] > 0 for d in matrices.values())
    for k, row in full["shells"].items():
        traces = []
        for key, d in matrices.items():
            a, b, mode = key.split("-")
            if a != k:
                continue
            assert mode in ca.allowed(a, b)
            assert d["shape"] == [case["sizes"][b], case["sizes"][a]]
            traces.append(d["sum_squared_eV"])
        assert sum(row["radiative_eV"]) == pytest.approx(sum(traces), rel=1e-10)
        assert np.allclose(
            row["total_eV"], np.array(row["auger_eV"]) + row["radiative_eV"]
        )
        if "probability" in row:
            assert row["auger"] + sum(row["probability"].values()) == pytest.approx(
                1.0, abs=1e-9
            )
    assert full["shells"]["K1"]["fluorescence"] == pytest.approx(
        full["yield_integral"], rel=1e-10
    )
    assert len(full["areas"]) == 17
    assert {
        "L1_E1",
        "L3_E1",
        "T1_M1",
        "M1_E1",
        "M3_E1",
        "S1_M1",
        "V3_E2",
        "V5_M3",
    } <= full["areas"].keys()
    y = full["spectrum"]["density_per_eV"]
    assert len(y) == 6001 and min(y) > 0
    assert trapezoid(y, dx=0.1) == pytest.approx(full["yield_integral"], rel=0.01)


@pytest.mark.xfail(
    strict=True, reason="Ca absolute Kα peaks still miss NIST Theory and old splitting"
)
def test_both_lines_and_splitting(archive):
    assert archive["report"]["beats_both"]


@pytest.mark.xfail(
    strict=True, reason="Principal-pole widths below fitted CaF2 natural widths"
)
def test_ca_cf_widths(archive):
    assert archive["report"]["widths_pass"]


@pytest.mark.xfail(
    strict=True, reason="Fluorescence probability above metallic Ca result"
)
def test_ca_fluorescence(archive):
    assert archive["report"]["yield_pass"]


def test_terminal_width_changes_shape_but_not_integrated_population(archive):
    curves = archive["cases"]["200"]["spectra"]
    full = curves["full"]
    for key in ("no_M_width", "no_lower"):
        assert curves[key]["areas"] == pytest.approx(
            full["areas"], rel=1e-10, abs=1e-15
        )
        assert curves[key]["lifetime_fs"] == pytest.approx(
            full["lifetime_fs"], rel=1e-10
        )
    assert (
        curves["no_M_width"]["principal"]["M3"]["fwhm"]
        < full["principal"]["M3"]["fwhm"]
    )
    assert (
        curves["no_lower"]["principal"]["L3"]["fwhm"] < full["principal"]["L3"]["fwhm"]
    )
    assert curves["no_M_donor"]["yield_integral"] < full["yield_integral"]
    assert all(k.endswith("_E1") for k in curves["dipole"]["areas"])
    assert archive["report"]["lifetime_stable"]
    with pytest.raises(ValueError, match="unknown lifetime"):
        ca.widths({}, {}, "misspelled")


def test_energy_order_controls_emission():
    # A lower pole at exactly the incoming energy can coexist with a lower
    # emitting state. It cannot be given a finite bare spontaneous rate.
    a, b = lt.decay([2.0], [[0.5]]), lt.decay([1.0, 2.0], np.zeros((2, 2)))
    z, r = lt.poles(a, b, [[2.0]], [[0.25], [0.0]])
    assert r.sum() == pytest.approx(0.125)
    assert np.all(z.imag < 0)
    with pytest.raises(ValueError, match="non-emissive"):
        lt.poles(a, b, [[2.0]], [[0.25], [0.25]])


def test_rephasing_does_not_change_joint_spectrum():
    d = np.array([[0.3, -0.1], [0.07, 0.4]])
    g = 0.5 * np.eye(2) + d.T @ d
    w = np.array([[0.2, 0.09], [0.09, 0.22]])
    rho = np.array([[0.4, -0.2], [-0.2, 0.6]])
    u, f = [4.0, 4.12], [0.7, 0.8]
    x = lt.integrated_population(u, g, rho)
    z, r = lt.poles(lt.decay(u, g), lt.decay(f, w), x, d)
    p, q = np.diag(np.exp(1j * np.array([0.1, -0.6]))), np.diag([1j, -1.0])
    rotated_g = p.conj().T @ g @ p
    rotated_x = lt.integrated_population(u, rotated_g, p.conj().T @ rho @ p)
    z2, r2 = lt.poles(
        lt.decay(u, rotated_g),
        lt.decay(f, q.conj().T @ w @ q),
        rotated_x,
        q.conj().T @ d @ p,
    )
    omega = np.linspace(1.0, 6.0, 241)
    assert np.allclose(
        density(omega, z2, r2), density(omega, z, r), rtol=1e-10, atol=1e-12
    )
