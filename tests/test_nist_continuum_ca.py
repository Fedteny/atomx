"""Angular signs, ionic closure, entrance projection and absolute Ca observables."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from atomx.angular import csf_hamiltonian as angular
from atomx.config.csf import enumerate_jj_csfs
from atomx.properties.transitions import kl_channels as channels
from docs.nist_continuum import ca


@pytest.fixture(scope="module")
def ions():
    z, _, config = ca.old.sat.ca.xes.PANEL["Ca"]
    shells = ca.old.kl.ke._parent(z, config)
    shells = [replace(s, occupation=s.occupation - int(s.n == 1)) for s in shells]
    parent = angular.csf_signature(ca.old.breit.csf_for(shells, "K"))
    blocks = ca.targets(shells)
    tables, err = ca.angular_tables(parent, blocks)
    assert err < 1e-11
    return parent, blocks, tables


def test_signed_interference_against_coupled_19_electron_ci(ions):
    """Nonfactorizing reciprocal Coulomb oracle, independent of radial DF."""
    parent, blocks, tables = ions

    def radial(key):
        if key[0] != "r":
            return 0.0
        _, rank, a, b, c, d = key

        def label(x):
            return 2 * x[0] + x[1] / 3

        u, v, w, t = map(label, (a, b, c, d))
        return (1 + u * v + w * t) / (100 * (1 + rank))

    checks = 0
    for k in ca.KAPPAS:
        states = [parent]
        groups = []
        for key, rows in blocks.items():
            j, parity, _ = key
            ke = 2 * abs(k) - 1
            if not abs(ke - j) <= 1 <= ke + j or parity != (-1) ** channels.l_of_kappa(
                k
            ):
                continue
            coeff = tables[key].get(k, np.zeros((len(rows), j + 1, 2)))
            start = len(states)
            lines = []
            for (ion, a, b), mat in zip(rows, coeff, strict=True):
                f = angular.csf_signature(ion)
                states.append(
                    angular.CSFSignature(
                        (*f.subshells, (9, k, 1)),
                        1,
                        (*f.coupling, (1, ke, 0)),
                    )
                )
                x, y = (a.n, a.kappa), (b.n, b.kappa)
                direct = radial(("r", a.l, (1, -1), x, (9, k), y))
                exchange = radial(("r", b.l, (1, -1), y, (9, k), x))
                lines.append(mat @ [direct, exchange])
            groups.append((slice(start, len(states)), lines))
        # The coupled 19-electron J=1/2 sector at fixed k needs every
        # compatible ionic angular momentum, even a dark one.
        matrix = angular.exact_block_matrix(states, radial)
        for section, lines in groups:
            exact = matrix[0, section]
            # A single common product→coupled phase cancels in the Gram,
            # but changing the sign of even one basis CSF does not.
            np.testing.assert_allclose(
                np.inner(lines, lines), np.outer(exact, exact), atol=2e-12, rtol=2e-12
            )
            checks += int(np.count_nonzero(abs(exact) > 1e-9) > 1)
    assert checks > 5


def test_two_hole_rules_and_bad_channel(ions):
    parent, blocks, _ = ions
    assert sum((j + 1) * len(v) for (j, p, h), v in blocks.items()) == 153
    assert len(blocks) == 13
    assert sum(map(len, blocks.values())) == 53
    c, a, b = blocks[0, 1, 2][0]
    f = angular.csf_signature(c)
    assert a == b and a.label == "4s1/2"
    pair = ((4, -1), (4, -1))
    mat = channels.magnetic_coefficients(parent, f, pair, -1)
    assert np.sum(mat) ** 2 == pytest.approx(1.0)
    assert not np.any(channels.magnetic_coefficients(parent, f, pair, 1))
    with pytest.raises(ValueError, match="occupations"):
        channels.magnetic_coefficients(parent, f, ((4, -1), (3, -1)), -1)
    with pytest.raises(ValueError, match="single K"):
        channels.magnetic_coefficients(parent, f, ((4, -1), (1, -1)), -1)
    with pytest.raises(ValueError, match="outgoing"):
        channels.magnetic_coefficients(parent, f, pair, 0)


def test_dark_bright_and_rerotation():
    amps = np.array([[[0.2, 0.4], [0.3, 0.5]], [[0.2, 0.4], [0.3, 0.5]]])
    basis = np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2)
    dark, one = channels.residual_strength(amps, basis[0])
    bright, two = channels.residual_strength(amps, basis[1])
    assert np.all(dark == 0)
    assert np.allclose(one, two) and np.allclose(bright, one + two)
    assert np.allclose(bright, np.sum(amps**2, axis=(0, 1)))
    assert np.allclose(channels.residual_strength(amps[::-1], -basis[1])[0], bright)
    for v in (basis[1] * 2, [np.nan, 1], [1j, 0]):
        with pytest.raises(ValueError, match="normalized"):
            channels.residual_strength(amps, v)


def test_project_spectator_and_4s_pair(ions):
    parent, _, _ = ions

    def state(end):
        return next(
            angular.csf_signature(c)
            for c in enumerate_jj_csfs("1s1 2s2 2p6 3s2 3p6 " + end)
            if c.total_J2 == 1
        )

    vals = channels.spectator_factors([parent, state("4s1 3d1"), state("3d2")])
    assert np.array_equal(vals, [[1, 1, 1], [1, 0.5, 0], [1, 0, 0]])
    with pytest.raises(ValueError, match="17 core"):
        channels.spectator_factors([angular.csf_signature(enumerate_jj_csfs("1s1")[0])])
    with pytest.raises(ValueError, match="empty"):
        channels.spectator_factors([])


def test_replace_old_real_and_imaginary_terms_exactly(ions):
    parent, _, _ = ions
    second = next(
        angular.csf_signature(c)
        for c in enumerate_jj_csfs("1s1 2s2 2p6 3s2 3p6 3d2")
        if c.total_J2 == 1
    )
    states = {
        h: dict(info=dict(ledger_Ha=dict(DF=-1.0)), blocks={}) for h in ca.old.LABELS
    }
    H = np.array([[-0.3, 0.4], [0.4, 0.7]])
    states["K"]["blocks"]["K1"] = dict(
        H=H, signatures=[parent, second], sizes=[2], labels=["K", "K"]
    )
    holes = {h: dict(shift_eV=0.0, width_eV=0.0) for h in states}
    states["neutral"] = dict(info=dict(holes=holes), blocks={})
    terms = np.array([[0.2, 0.6], [0.04, 0.07], [0.01, 0.03]])
    for shift, width in ((0.0, 0.0), (-2.0, 5.0), (4.0, 1.0)):
        holes["K"] = dict(shift_eV=shift, width_eV=width)
        levels, _ = ca.replace_k(states, terms, 1)
        e, v, g = levels["K1"]
        assert np.allclose((v * e) @ v.T, H + np.diag([0.25, 0.2]))
        assert np.allclose(v @ g @ v.T, np.diag([0.70, 0.60]))
        assert abs(g[0, 1]) > 0.01
        assert np.min(np.linalg.eigvalsh(g)) > 0


@pytest.fixture(scope="module")
def archive():
    return json.loads(Path(ca.__file__).with_suffix(".json").read_text())


def test_identity_and_no_double_count(archive):
    assert archive["sources"] == ca.sources()
    assert archive["report"] == ca.score(archive["cases"], archive["kl_reference"])
    old = ca.previous()
    assert archive["observations"] == old["observations"]
    assert archive["kl_reference"] == old["kl_reference"]
    assert archive["timing"]["rss_upper_MiB"] < 8192
    for ns, case in archive["cases"].items():
        assert case["radial_error"] < 1e-8 and case["branches"] == 217
        for h, state in case["states"].items():
            ref = old["cases"][ns]["states"][h]
            assert state["spinor_sha256"] == ref["spinor_sha256"]
            assert state["grid_sha256"] == ref["grid_sha256"]
        assert all(ca.changes_ok(d, 1e-6, 1e-8) for d in case["replay"].values())
        for name, data in case["projection"].items():
            grid, tag, depth = name.split("_")
            parts = case["continuum"][grid]["terms_eV"][tag]
            assert np.allclose(
                data["projected_eV"][0], np.sum(parts, axis=0), atol=1e-12, rtol=0
            )
            assert sum(data["preparation"]) == pytest.approx(1.0, abs=1e-12)
            assert sum(data["Auger_eV"]) == pytest.approx(
                sum(v[1] for v in data["projected_eV"]), abs=1e-10
            )
            if tag in ("valence", "coherent", "incoherent"):
                assert data["width_offdiag_eV"] > 1e-6
        for row in case["spectra"].values():
            assert row["auger"] + row["yield_integral"] == pytest.approx(1.0, abs=1e-9)
            assert row["sylvester_relative"] < 1e-8


def test_radiation_and_full_curves(archive):
    old = ca.previous()["cases"]["200"]["spectra"]["full"]
    for name in ("native_valence_3", "refined_coherent_3"):
        row = archive["cases"]["200"]["spectra"][name]
        assert row["rate_matrices"].keys() == old["rate_matrices"].keys()
        for mode, channel in row["rate_matrices"].items():
            if not mode.startswith("K1-"):
                assert old["rate_matrices"][mode] == channel
        curve = row["spectrum"]
        assert curve["start_eV"] == 3500.0 and curve["step_eV"] == 0.1
        density = np.array(curve["density_per_eV"])
        assert density.shape == (6001,) and np.min(density) >= 0
        assert np.sum(density) * curve["step_eV"] == pytest.approx(
            row["yield_integral"], rel=0.005
        )
        assert row["shells"]["K1"]["fluorescence"] == pytest.approx(
            row["yield_integral"], abs=1e-9
        )


def test_reconstruct_all_pairs_and_ionic_eigensystems(archive):
    for ns, c in archive["cases"].items():
        for mesh, run in c["continuum"].items():
            assert run["angular_error"] < 1e-11 and run["gram"] < 1e-7
            assert run["rotation"] < 1e-11 and run["field_error"] < 1e-8
            assert run["insertion_error"] < 1e-11
            assert (run["ns"] == int(ns)) == (mesh == "native")
            sums = {k: np.zeros((3, 2)) for k in ca.TAGS}
            for b in run["blocks"]:
                T = np.asarray(b["threshold_matrix_Ha"])
                assert len(b["roots"]) == 2 * len(T)
                assert np.allclose(T, T.T)
                vectors = []
                for root in b["roots"]:
                    assert sum(root["occupation"]) == pytest.approx(18.0)
                    v = np.array(root["vector"])
                    t = root["threshold_Ha"]
                    if root["mixed"]:
                        vectors.append(v)
                        assert np.max(abs(T @ v - v * t)) < 1e-9
                    else:
                        assert v @ T @ v == pytest.approx(t, abs=1e-10)
                    for w in root["waves"]:
                        assert 0 < w["bounds_Ha"][0] < t < w["bounds_Ha"][1]
                        assert w["positive_roots"] > 5
                        for tag in ca.TAGS:
                            pair = w.get(tag + "_eV", [0.0, 0.0])
                            assert pair[1] >= 0
                            sums[tag][b["holes_4s"]] += pair
                assert np.allclose(
                    np.inner(vectors, vectors), np.eye(len(vectors)), atol=1e-12
                )
            for k, v in sums.items():
                assert np.allclose(v, run["terms_eV"][k], atol=1e-12, rtol=0)
            assert np.array_equal(sums["resolved"][0], sums["valence"][0])
            assert sums["valence"][1, 1] > sums["valence"][2, 1] > 0
            assert abs(sums["incoherent"][0, 1] - sums["coherent"][0, 1]) > 1e-3


def test_numerical_and_yield_gates(archive):
    checks = archive["report"]["validation"]
    for name, v in checks.items():
        if name.startswith("insertion"):
            assert v["passed"]
        else:
            assert v["tests"]["numerical"]
            assert all(v["tests"][ns]["fluorescence"] for ns in ("160", "200"))


@pytest.mark.xfail(
    strict=True,
    reason="Ca K energies and widths are development gates",
    raises=AssertionError,
)
@pytest.mark.parametrize("target", ["kl", "km", "widths"])
def test_experimental_gates(archive, target):
    tests = archive["report"]["validation"]["native_valence"]["tests"]
    assert all(tests[n][target] for n in ("160", "200"))
