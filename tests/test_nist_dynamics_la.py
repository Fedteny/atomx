"""Signed bath moments, Bloch projections and four unshifted film windows."""

import json

import numpy as np
import pytest

from atomx.properties.transitions import la_bath as bath


def test_lanczos_matrix_moments_and_signed_rotation():
    rng = np.random.default_rng(731)
    frame, _ = np.linalg.qr(rng.standard_normal((15, 4)))
    energies = np.linspace(-3, 4, 15)
    h, info = bath.bath_block(energies, frame)
    for power in range(4):
        exact = frame.T @ ((energies[:, None] ** power) * frame)
        np.testing.assert_allclose(
            np.linalg.matrix_power(h, power)[:4, :4], exact, rtol=0, atol=1e-12
        )
    assert info["moment_residuals"][4] > 1e-6
    assert np.max(abs(h[:4, 4:])) > 0.1
    u, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    w = np.kron(np.eye(2), u)
    rotated = bath.bath_block(energies, frame @ u)[0]
    np.testing.assert_allclose(rotated, w.T @ h @ w, atol=1e-12)
    with pytest.raises(ValueError, match="invalid"):
        bath.bath_block(energies, frame * 0.9)
    with pytest.raises(ValueError, match="ambiguous"):
        bath.bath_block(np.ones(15), frame)


def test_finite_temperature_removal_zero_and_phase():
    la = np.column_stack([np.arange(12).reshape(4, 3), np.arange(48, 60).reshape(4, 3)])
    oxygen = np.arange(24, 48)
    s = np.eye(60)[None, :, :]
    e = np.arange(60, dtype=float)[None, :]
    occ = np.zeros_like(e)
    occ[:, :57] = 2
    a = bath.periodic_shells(e, occ, s, s, la, oxygen)
    b = bath.periodic_shells(e + 71, occ, -s, s, la, oxygen)
    assert a[2]["la5p_eV"] == pytest.approx(5.5)
    assert a[2]["cell_O2p_minus_La5p_eV"] == pytest.approx(30)
    np.testing.assert_allclose(a[1], b[1], atol=1e-12)
    np.testing.assert_allclose(a[0], -b[0], atol=1e-12)
    with pytest.raises(ValueError, match="not isolated"):
        bath.periodic_shells(np.zeros_like(e), occ, s, s, la, oxygen)
    with pytest.raises(ValueError, match="inconsistent"):
        bath.periodic_shells(e, 0.9 * occ, s, s, la, oxygen)


def test_image_phase_and_missing_translation_rejected():
    frame = np.broadcast_to(np.eye(24), (4, 24, 24))
    k = np.array([[0, 0, 0], [0, 0.5, 0], [0.5, 0, 0], [0.5, 0.5, 0]])
    sites = [2, 5, 5, 4, 4, 7, 7, 7, 7]
    translations = (-k * 2).astype(int)
    images = translations[[0, 0, 2, 0, 1, 0, 1, 2, 3]]
    q = bath.cage_frame(frame, k, sites, images)
    np.testing.assert_allclose(q.T @ q, np.eye(27), atol=1e-12)
    assert q[2 * 24 + 15, 3] == -q[2 * 24 + 15, 6] == 0.5
    with pytest.raises(ValueError, match="aliased"):
        bath.cage_frame(frame[:1], k[:1], sites, images)
    with pytest.raises(ValueError, match="complex"):
        bath.cage_frame(frame, k / 2, sites, images)


def test_no_duplicate_energies_and_spectator_hole_sign():
    fo = np.diag([-8, -7, -6, -3, -2])
    fv = np.array([[6.0, 0.21], [0.21, 7.0]])
    bases = np.eye(2)
    blocks = np.repeat(
        (np.kron(np.eye(5), fv) - np.kron(fo, bases))[None, :, :], 2, axis=0
    )
    matrix = np.array(
        [
            [4.0, 0, 0.5, -0.8],
            [0, 5, -1.0, 0.2],
            [0.5, -1, 3.1, 0.0],
            [-0.8, 0.2, 0.0, 3.3],
        ]
    )
    out = bath.replace_holes(blocks, fo, fv, bases, matrix, "dynamic")
    np.testing.assert_almost_equal(blocks, out[:, :10, :10])
    np.testing.assert_almost_equal(
        out[0, 6:, 6:], np.kron(np.eye(4), fv + 7 * bases) - np.kron(matrix, bases)
    )
    np.testing.assert_allclose(
        out,
        bath.replace_holes(
            blocks, fo + 3 * np.eye(5), fv + 3 * bases, bases, matrix, "dynamic"
        ),
    )
    shifted = matrix.copy()
    shifted[0, 0] += 1
    static = bath.replace_holes(blocks, fo, fv, bases, shifted, "static")
    assert static[1, 6, 6] == blocks[1, 6, 6] - 1
    with pytest.raises(ValueError, match="incompatible"):
        bath.replace_holes(blocks, fo, fv, bases, shifted, "other")


@pytest.fixture(scope="module")
def archive():
    pytest.importorskip("pyscf")
    from docs.nist_dynamics import la

    d = json.loads((la.HERE / "la.json").read_bytes())
    assert d["source_sha256"] == la.inputs()
    assert d["summary"] == la.summary(d["films"])
    return d


def test_stationarity_and_occupied_shells(archive):
    from docs.nist_dynamics import la

    for row in archive["films"].values():
        for mode, item in row["bloch"].items():
            assert item["electrons"] == pytest.approx(114, abs=1e-8)
            assert abs(item["integrated_number"] - 114) < 0.01
            assert item["residual_Ha"] < 1e-5 and item["change"] < 1e-5
            assert item["core_gap_eV"] > 0
            assert 1 >= item["la_weight_min"] > 0.9
            e = np.array(item["bands"])
            occ, mu = la.occupations(e)
            assert mu == pytest.approx(item["mu_Ha"])
            np.testing.assert_allclose(occ, item["occupations"], atol=1e-12)
            if mode != "gamma":
                h = np.array(item["bath_eV"])
                assert h.shape == (54, 54)
                assert max(item["moment_residuals"][:4]) < 1e-9
                assert item["moment_residuals"][4] > 1e-8
                np.testing.assert_allclose(h, h.T, atol=1e-11)
                assert np.trace(h[:27, :27]) / 27 == pytest.approx(item["cage_eV"])
                np.testing.assert_allclose(
                    np.linalg.svd(h[:27, 27:], compute_uv=False),
                    item["coupling_eV"],
                    atol=1e-11,
                )
        for v in row["fragments"].values():
            assert v["ground"]["gradient_Ha"] < 1e-5
            assert all(d["donor_orientation_min"] > 0.5 for d in v["fields"].values())
    assert archive["films"]["lco"]["bloch"]["gamma"]["pySCF_operator_max_Ha"] < 1e-7


def test_unshifted_profiles_and_controls(archive):
    from docs.nist_dynamics import la

    scans = la.old.rixs.films(la.old.rixs.records())
    for tag, row in archive["films"].items():
        meta, x, y = scans[tag]
        assert all(meta[k] == row[k] for k in ("id", "data_sha256", "sha256"))
        for label, (_, nr, _, mode) in la.VARIANTS.items():
            item = row["models"][label]
            assert item["n"] == 4 * 7 * int(nr) * (75 if mode == "dynamic" else 48)
            assert max(item["residual_eV"], item["gas_residual_eV"]) < 1e-8
            assert 0 < item["window_fraction"] < 1
            p = np.asarray(item["normalized_profile"])
            assert len(p) == 214 and p.min() >= 0
            assert x[p.argmax()] == item["maximum_eV"]
            assert la.old.rixs.trapezoid(p, x) == pytest.approx(1)
            assert la.old.compare(x, y, p) == pytest.approx(item["absolute"], abs=1e-11)
            assert item["d1_error_eV"] == pytest.approx(
                item["d1_eV"] - la.old.rixs.FILMS[tag][1]
            )
        assert row["models"]["bath"]["quad_relative"] < 1e-7
    assert archive["summary"]["moment_max_eV"] < 1e-8
    with pytest.raises(ValueError, match="films"):
        la.summary({"lco": archive["films"]["lco"]})


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Diffuse f projection fails the previous identity criterion",
)
def test_radial_weight(archive):
    for row in archive["films"].values():
        assert min(row["fragments"]["main"]["fields"]["3"]["f_weights"]) > 0.5


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Partly occupied valence directions are ambiguous in the main grid",
)
def test_valence_projection(archive):
    for row in archive["films"].values():
        assert row["bloch"]["main"]["oxygen_weight_min"] > 0.5


@pytest.mark.parametrize("control", ["gamma", "fine"])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Periodic removal threshold changes on resampling",
)
def test_periodic_convergence(archive, control):
    assert archive["summary"]["transfer_difference_eV"][control] < 0.01


@pytest.mark.parametrize("control", ["double", "small"])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Radial or oxygen variation exceeds tolerance",
)
def test_fragment_convergence(archive, control):
    assert max(archive["summary"]["changes"][control].values()) < 0.01


@pytest.mark.parametrize("control", ["periodic3_active", "TDA"])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="No joint gain in centroid, retained intensity and profile",
)
def test_joint_experiment_gate(archive, control):
    assert all(archive["summary"]["against"][control].values())


def test_atomic_and_film_identity(archive):
    from docs.nist_dynamics import la

    old = json.loads(la.BASE.read_bytes())
    assert archive["NIST_sha256"] == old["NIST_sha256"]
    score = archive["gas"]["score"]
    assert score["errors_eV"] == pytest.approx(
        old["atom"]["score"]["errors_eV"], abs=1e-8
    )
    assert len(score["errors_eV"]) == 6
    assert len(score["intervals"]) == 2
    for key, items in score["intervals"].items():
        assert items == pytest.approx(old["atom"]["score"]["intervals"][key], abs=1e-8)
    for tag, row in archive["films"].items():
        assert (
            row["models"]["periodic3_active"]
            == old["films"][tag]["models"]["periodic3_active"]
        )
        assert row["models"]["TDA"] == old["films"][tag]["models"]["TDA"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Body-centred oxygen sites remain inequivalent even on the finer FFT mesh",
)
def test_body_centering(archive):
    for row in archive["films"].values():
        y = np.array(row["bloch"]["fine"]["site_eV"])
        assert np.max(abs(y[:4] - y[4:])) < 0.01


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="The bath has no matrix element between two local source states",
)
def test_centroid_in_reported_bounds(archive):
    assert archive["summary"]["means"]["bath"]["within"]
