"""Independent angular, radial and causal controls for the local La response."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import erfc, roots_hermite

from docs.nist_response import la


@pytest.fixture(scope="module")
def data():
    return json.loads(Path(la.__file__).with_suffix(".json").read_bytes())


def test_oxygen_cage_from_fractional_coordinates():
    # Conventional-cell 4c,4e positions with I centering, 27 periodic images.
    base = np.array([(0, 0.5, 0), (0.5, 0, 0), (0, 0, 0.1828), (0, 0, -0.1828)])
    motif = np.vstack([base, base + 0.5])
    offsets = np.indices((3, 3, 3)).reshape(3, -1).T - 1
    coords = (motif[None] + offsets[:, None]).reshape(-1, 3) - [0, 0, 0.3606]
    for a, c in la.LATTICE.values():
        vectors = coords * [a, a, c]
        distances = np.linalg.norm(vectors, axis=1)
        idx = np.argsort(distances)
        assert distances[idx[9]] > distances[idx[8]]
        actual = la.cage(a, c) * la.BOHR_RADIUS_M * 1e10
        assert sorted(map(tuple, actual.round(10))) == sorted(
            map(tuple, vectors[idx[:9]].round(10))
        )
    with pytest.raises(ValueError):
        la.cage(-1, 13)


def test_harmonics_and_particle_hole_sign():
    spins = ((0, 1, 1), (1, -2, 1), (1, -2, 3))
    np.testing.assert_allclose(la.harmonics(spins, 0, 0), np.eye(3), atol=1e-13)
    # <p_m | P_2 | p_m> = (2/5, -1/5) for m=0,1. Rephase p1/2 vs p3/2
    # in the same Grant convention as the jj-to-LS transform in nist_spin.
    rot = np.array([[1, -np.sqrt(2)], [np.sqrt(2), 1]]) / np.sqrt(3)
    expected = rot @ np.diag([0.4, -0.2]) @ rot.T
    np.testing.assert_allclose(la.harmonics(spins, 2, 0)[:2, :2], expected, atol=1e-13)
    assert la.harmonics(spins, 2, 0)[2, 2] == pytest.approx(-0.2)
    rng = np.random.default_rng(91)
    p, sp, h, sh = rng.normal(size=(4, 3, 3))
    u = rng.normal(size=(3, 3, 5))
    w = u.reshape(9, 5)
    reference = w.T @ (np.kron(p, sh.T) - np.kron(sp, h.T)) @ w
    np.testing.assert_allclose(la.particle_hole(u, p, sp, h, sh), reference, atol=1e-12)
    np.testing.assert_allclose(la.particle_hole(u, sp, sp, sh, sh), 0, atol=1e-14)


def test_penetration_and_momentum_against_shell_theorem():
    # One diffuse Gaussian, with the remaining 8 electrons at the nucleus.
    # Its analytic monopole at La follows from integrating erfc(alpha*d) dd.
    row = np.array([2, 0, 0, 0, 0, 8, 25.0, 1, 1, 1, 1])
    radius = 4.6
    r = np.array([1e-4, 1.0, 3.0, radius, 6.0])
    beta = 2 * np.pi * la.BOHR_RADIUS_M * 1e10 / 5

    def integral(d):
        return d * erfc(beta * d) - np.exp(-((beta * d) ** 2)) / (beta * np.sqrt(np.pi))

    reference = 2 * erfc(beta * radius) / radius - (
        integral(radius + r) - integral(abs(radius - r))
    ) / (radius * r)
    result = la.penetration(r, np.array([radius]), row, 64)
    np.testing.assert_allclose(result[0][0], reference, rtol=0, atol=1e-11)
    xyz = la.cage(*la.LATTICE["lco"])
    point = la.oxygen_field(r, xyz)
    dist = np.linalg.norm(xyz, axis=1)
    exact = (
        2 * la.HARTREE_EV * np.sum(1 / np.maximum(r[:, None], dist) - 1 / dist, axis=1)
    )
    np.testing.assert_allclose(point[0, 0], exact, atol=1e-11)
    assert abs(point[4, 4][2]) > 1e-3
    np.testing.assert_allclose(point[4, -4], point[4, 4])
    with pytest.raises(ValueError):
        la.oxygen_field(r, xyz[:-1])
    with pytest.raises(ValueError):
        la.oxygen_field(r, xyz, raw_charge=True)
    # Test all k=0,2,4,6 and q=0,±4 by a separate finite-band transform.
    # With all electrons diffuse the analytic extension above 6 per Å is negligible.
    diffuse = np.array([10, 0, 0, 0, 0, 0, 25.0, 1, 1, 1, 1])
    analytic = la.oxygen_field(r, xyz, diffuse)
    reciprocal = la.oxygen_field(r, xyz, fourier=la.transform_grid(r, diffuse, 512))
    assert analytic.keys() == reciprocal.keys()
    for k, v in analytic.items():
        np.testing.assert_allclose(v, reciprocal[k], atol=1e-10, rtol=0)


def test_signed_dipole_all_m_against_explicit_hole_contraction():
    p, c, h = (100, 3), (4, 2), (5, -2)
    spaces = {k: {(p, h): 1.0} for k in la.KEYS}
    orb = {
        k: (np.ones(1), np.zeros(1))
        for k in (*la.prior.CORE, *la.ci.P, (4, 1), (4, -2))
    }
    radial = la.radial.make_grid_workspace([1.0], [1.0])
    source = la.emission({(p, c): 1.0}, spaces, orb, radial)
    assert np.linalg.norm(source) > 0
    for n, (key, M) in enumerate(la.BASIS):
        for a, m in enumerate(la.POL):
            for b, q in enumerate(la.POL):
                amp = 0.0
                if m + q == M and key[2] <= 2:
                    for mp in range(-5, 6, 2):
                        mc, mh = mp - 2 * m, mp - 2 * M
                        if abs(mc) <= 3 and abs(mh) <= 3:
                            amp -= (
                                la.rixs.tensor(3, 2, 1, m, mp)
                                * la.rixs.tensor(3, -2, key[2], M, mp)
                                * la.ckm(2, mc, -2, mh, 1, 2 * q)
                            )
                assert source[n, a, b] == pytest.approx(amp, abs=1e-12)


def test_causal_response_against_explicit_gaussian_average():
    x = np.linspace(17.9, 18.9, 21)
    h = np.array([[18.1, 0.16], [0.16, 18.31]])
    source = np.array([[1.0, 1.0], [0.68, -0.68]])
    width = np.array(la.rixs.GAMMA)
    result = la.retarded(x, h, width, source)
    nodes, weights = roots_hermite(96)
    sigma = la.rixs.FWHM / np.sqrt(8 * np.log(2))
    direct = []
    for energy in x:
        z = (energy + np.sqrt(2) * sigma * nodes)[:, None, None]
        g = np.linalg.inv(z * np.eye(2) - h + 1j * np.diag(width))
        v = np.diagonal(source.T @ g @ source, axis1=-2, axis2=-1)
        direct.append(-weights @ v.imag / np.pi**1.5)
    np.testing.assert_allclose(result, direct, atol=1e-11, rtol=0)
    assert np.max(abs(result[:, 0] - result[:, 1])) > 1
    with pytest.raises(ValueError):
        la.retarded(x, h, -width, source)
    with pytest.raises(ValueError):
        la.retarded(x, h, width, 0 * source)


def test_payload_rejection(tmp_path):
    wrong = tmp_path / "wrong"
    wrong.write_text("O2-")
    with pytest.raises(ValueError, match="changed DABAX"):
        la.oxygen_data(wrong)
    with pytest.raises(ValueError, match="changed RIXS window"):
        la.compare(np.arange(213), np.arange(213), np.ones(213))
    with pytest.raises(ValueError, match="all four"):
        la.summary({}, {}, "finite")


def test_atomic_replay_and_operator_controls(data):
    assert data["source_sha256"] == la.sources()
    assert data["NIST_sha256"] == la.base.TSV_SHA
    assert data["DABAX_sha256"] == la.DABAX_SHA
    assert len(la.BASIS) == 84
    history = json.loads(la.HISTORY.read_bytes())
    table = {
        k: history["NIST_cm1"][la.base.label(k)]
        for k in la.KEYS
        if la.base.label(k) in history["NIST_cm1"]
    }
    for stage in data["results"].values():
        gas = stage["atom"]
        assert gas["drift_eV"] < 1e-8
        levels = {k: gas["levels"][la.base.label(k)] for k in la.KEYS}
        assert all(
            v["J1l_weight"] > 0.5 and v["residual_Ha"] < 1e-9 for v in levels.values()
        )
        assert la.base.score(levels, table) == gas["score"]
        iv = gas["score"]["intervals"]
        assert iv["p3/2[3/2]"]["theory_eV"] > 0 > iv["p3/2[5/2]"]["theory_eV"]
        assert gas["score"]["mae_eV"] < 0.25
    for name in ("point", "finite"):
        assert data["summary"][name]["max_level_change_eV"] < 0.01
        assert data["summary"][name]["max_d1_change_eV"] < 0.01


def test_four_film_raw_replay(data):
    films = data["results"]["100"]["films"]
    history = json.loads(la.HISTORY.read_bytes())
    for tag, (meta, x, y) in la.rixs.films(la.rixs.records()).items():
        f = films[tag]
        assert meta["data_sha256"] == f["data_sha256"]
        prev = history["films"]["scans"][tag]["scores"]["two_free"]["absolute"]
        for k in ("R", "r"):
            assert f["atom"]["absolute"][k] == pytest.approx(prev[k], abs=1e-10)
        assert f["finite"]["fourier_change_eV"] < 1e-3
        assert f["finite"]["d2_flip"]["average_relative"] < 1e-9
        assert f["finite"]["d2_flip"]["along_c_relative"] > 0.04
        assert f["finite"]["d2_flip"]["in_plane_relative"] > 0.02
        assert (
            max(f["finite"][k] for k in ("quad_error_eV", "fourier_quad_error_eV"))
            < 1e-4
        )
        for name in ("point", "finite"):
            d = f[name]
            c = d["scalar_components"]
            assert c["weight"] > 0.9
            assert c["f_eV"] - c["p_eV"] == pytest.approx(
                d["d1_eV"] - f["atom"]["d1_eV"], abs=1e-10
            )
            assert len(d["levels_eV"]) == len(d["d1_weights"]) == 84
            assert np.dot(d["levels_eV"], d["d1_weights"]) == pytest.approx(d["d1_eV"])
            profile = np.asarray(d["normalized_profile"])
            assert profile.shape == (214,) and min(profile) >= 0
            assert la.rixs.trapezoid(profile, x) == pytest.approx(1)
            assert la.compare(x, y, profile) == pytest.approx(d["absolute"], abs=1e-11)
        assert f["point"]["d1_eV"] < f["atom"]["d1_eV"] < f["finite"]["d1_eV"]
    for name in ("point", "finite"):
        for k, v in la.summary(films, history, name).items():
            assert data["summary"][name][k] == v
    assert all(data["summary"]["finite"]["against"]["two_free"].values())
    assert data["summary"]["finite"]["doped_order"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Finite oxygen density leaves all four D1 centers too low",
)
def test_all_absolute_centers(data):
    assert data["summary"]["finite"]["all_within"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Ca and Sr overlap at the XRD uncertainty corners",
)
def test_order_survives_structure_uncertainty(data):
    assert data["summary"]["finite"]["ordered_at_corners"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="No gain against TDA on the original RIXS windows",
)
def test_wins_each_window(data):
    assert all(data["summary"]["finite"]["against"]["TDA"].values())
