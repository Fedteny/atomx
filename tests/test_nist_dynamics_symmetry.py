"""Translation covariance and LCO periodic-removal replays."""

import json

import numpy as np
import pytest

pytest.importorskip("pyscf")
from docs.nist_dynamics import symmetry as study


def test_translation_has_nontrivial_phase_and_metric():
    c = study.la.cell("lco", 50)
    k = c.make_kpts([2, 2, 1])
    t = study.translation(c, c.get_scaled_kpts(k))
    overlap = study.la.real(c.pbc_intor("int1e_ovlp", kpts=k, hermi=1))
    assert t.shape == (4, 154, 154)
    np.testing.assert_allclose(t[1] @ t[1], -np.eye(c.nao), atol=1e-13)
    np.testing.assert_allclose(study.average(overlap, t), overlap, atol=1e-11, rtol=0)
    # Treating the image as an unsigned exchange of the two motifs fails.
    assert np.max(abs(study.average(overlap, abs(t)) - overlap)) > 0.1
    rng = np.random.default_rng(899)
    a = rng.normal(size=t.shape)
    a = a + a.transpose(0, 2, 1)
    invariant = study.average(a, t)
    np.testing.assert_allclose(study.average(invariant, t), invariant, atol=1e-12)
    np.testing.assert_allclose(invariant @ t, t @ invariant, atol=1e-12)
    assert np.linalg.norm(invariant - study.average(a, abs(t))) > 1
    with pytest.raises(ValueError, match="not a real"):
        study.translation(c, np.array([[0.25, 0, 0]]))


@pytest.fixture(scope="module")
def data():
    path = study.HERE / "symmetry.json"
    d = json.loads(path.read_bytes())
    assert d["sources"] == study.inputs()
    assert d["summary"] == study.comparison(d["rows"])
    return d


def test_even_repairs_before_projection(data):
    for key, (mode, even) in study.RUNS.items():
        cell = study.la.cell("lco", study.la.MODES[mode][0])
        row = data["rows"][key]
        np.testing.assert_array_equal(
            row["mesh"], cell.mesh + int(even) * (cell.mesh % 2)
        )
        y = np.array(row["site_eV"])
        assert np.max(abs(y[:4] - y[4:])) == pytest.approx(
            row["equivalent_difference_eV"], abs=1e-13
        )
        assert row["equivalent_difference_eV"] < 1e-6
        assert row["residual_Ha"] < 1e-5
        assert row["metric_defect"] < 1e-9
        assert row["electrons"] == pytest.approx(114, abs=1e-8)
        assert abs(row["integrated_number"] - 114) < 0.01
        if even:
            assert row["raw_core_defect_eV"] < 1e-6
            assert row["raw_fock_defect_eV"] < 1e-6
            assert row["raw_residual_Ha"] < 1e-5
        else:
            assert row["raw_core_defect_eV"] > 0.1
            assert row["raw_residual_Ha"] > 1e-3
        h = np.array(row["bath_eV"])
        assert row["cage_eV"] == pytest.approx(np.trace(h[:27, :27]) / 27)
        assert row["fermi_eV"] == pytest.approx(
            row["mu_Ha"] * study.EV - row["la5p_eV"]
        )
        assert max(row["moment_residuals"][:4]) < 1e-9


def test_lco_spectra_preserve_diagonal_and_scan(data):
    la = study.la
    meta, x, y = la.old.rixs.films(la.old.rixs.records())["lco"]
    assert all(data[k] == meta[k] for k in ("id", "sha256", "data_sha256"))
    reference = json.loads((study.HERE / "la.json").read_bytes())["films"]["lco"]
    assert (
        data["fragment_sha256"]
        == reference["fragments"]["main"]["fields"]["3"]["matrix_sha256"]
    )
    for item in data["rows"].values():
        spectrum = item["spectrum"]
        assert spectrum["n"] == 6300
        assert spectrum["residual_eV"] < 1e-8
        assert spectrum["quad_relative"] < 1e-7
        assert abs(spectrum["d1_eV"] - reference["models"]["local"]["d1_eV"]) < 1e-8
        p = np.array(spectrum["normalized_profile"])
        assert len(p) == 214 and p.min() >= 0
        assert la.old.rixs.trapezoid(p, x) == pytest.approx(1.0)
        assert x[p.argmax()] == spectrum["maximum_eV"]
        assert la.old.compare(x, y, p) == pytest.approx(spectrum["absolute"], abs=1e-11)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="A projected odd FFT grid is not stationary without its constraint",
)
def test_unaveraged_odd_scf(data):
    assert (
        max(data["rows"][key]["raw_residual_Ha"] for key in ("odd50", "odd65")) < 1e-5
    )


def test_even_cage_moment_and_oxygen_weights(data):
    assert data["summary"]["even"]["cage_difference_eV"] < 0.01
    assert (
        min(data["rows"][key]["oxygen_weight_min"] for key in ("even50", "even65"))
        > 0.5
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="The chemical-potential offset is not converged by restoring centring",
)
def test_fermi_threshold(data):
    assert data["summary"]["even"]["fermi_difference_eV"] < 0.01


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Odd FFT quadrature with only a symmetry projection does not converge the cage moment",
)
def test_projected_odd_cage(data):
    assert data["summary"]["odd"]["cage_difference_eV"] < 0.01


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="The maximum moves one measured step between the two even meshes",
)
def test_even_window_maximum(data):
    assert data["summary"]["even"]["peak_difference_eV"] < 0.010
