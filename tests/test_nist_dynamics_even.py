"""Unshifted four-film replay and LCO-independent checks for the even grids."""

import json

import numpy as np
import pytest

pytest.importorskip("pyscf")
from docs.nist_dynamics import even


@pytest.fixture(scope="module")
def data():
    path = even.HERE / "even.json"
    result = json.loads(path.read_bytes())
    assert path.stat().st_size < 2 * 1024**2
    assert result["sources"] == even.inputs()
    assert result["summary"] == even.summarize(result["films"])
    return result


def test_merge_rejects_loss_of_film(data):
    with pytest.raises(ValueError, match="three"):
        even.merged({"lcco": data["films"]["lcco"]})
    with pytest.raises(ValueError, match="three"):
        even.merged({"lco": {}, **data["films"]})


def test_atom_and_image_equivalence_before_and_after_symmetry(data):
    previous = json.loads((even.HERE / "la.json").read_bytes())
    assert data["NIST_sha256"] == previous["NIST_sha256"]
    for tag, rows in even.merged(data["films"]).items():
        ref = previous["films"][tag]
        if tag != "lco":
            assert (
                data["films"][tag]["fragment_sha256"]
                == ref["fragments"]["main"]["fields"]["3"]["matrix_sha256"]
            )
        for key, row in rows.items():
            refbloch = ref["bloch"][even.symmetry.RUNS[key][0]]
            mesh = np.array(refbloch["mesh"])
            np.testing.assert_array_equal(row["mesh"], mesh + mesh % 2)
            assert row["k"] == refbloch["k"]
            assert row["cutoff_Ha"] == refbloch["cutoff_Ha"]
            assert max(row["residual_Ha"], row["raw_residual_Ha"]) < 1e-5
            assert abs(row["electrons"] - 114) < 1e-8
            assert abs(row["integrated_number"] - 114) < 0.01
            assert max(row["raw_fock_defect_eV"], row["raw_core_defect_eV"]) < 1e-6
            centers = np.array(row["site_eV"])
            err = np.max(abs(centers[:4] - centers[4:]))
            assert err == pytest.approx(row["equivalent_difference_eV"], abs=1e-13)
            assert err < 1e-6
            assert min(row["la_weight_min"], row["oxygen_weight_min"]) > 0.5
            assert row["cage_eV"] == pytest.approx(
                np.trace(np.array(row["bath_eV"])[:27, :27]) / 27
            )
            assert max(row["moment_residuals"][:4]) < 1e-9
            assert row["fermi_eV"] == pytest.approx(
                even.EV * row["mu_Ha"] - row["la5p_eV"]
            )


def test_spectrum_archive_preserves_raw_windows(data):
    la = even.la
    scans = la.old.rixs.films(la.old.rixs.records())
    ref = json.loads((even.HERE / "la.json").read_bytes())["films"]
    for tag, rows in even.merged(data["films"]).items():
        meta, x, y = scans[tag]
        if tag != "lco":
            assert all(
                data["films"][tag][k] == meta[k]
                for k in ("id", "sha256", "data_sha256")
            )
        for row in rows.values():
            z = row["spectrum"]
            assert z["n"] == 6300
            assert z["residual_eV"] < 1e-8
            assert z["quad_relative"] < 1e-7
            assert abs(z["d1_eV"] - ref[tag]["models"]["local"]["d1_eV"]) < 1e-8
            m = np.array(z["normalized_profile"])
            assert m.shape == (214,) and m.min() >= 0
            assert 0 < z["window_fraction"] < 1
            assert x[m.argmax()] == z["maximum_eV"]
            assert la.old.rixs.trapezoid(m, x) == pytest.approx(1.0)
            assert la.old.compare(x, y, m) == pytest.approx(z["absolute"], abs=1e-11)


@pytest.mark.parametrize("metric", ["cage_eV", "fermi_eV", "peak_eV"])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Restoring body centring does not establish four-film grid convergence",
)
def test_four_film_mesh_convergence(data, metric):
    assert max(d[metric] for d in data["summary"]["changes"].values()) < 0.010


@pytest.mark.parametrize("base", ["bath", "local", "TDA"])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Centroid, area and profile did not improve together",
)
def test_experimental_joint_gate(data, base):
    assert all(data["summary"]["against"][base].values())


def test_even_window_and_local_first_moment(data):
    for changes in data["summary"]["changes"].values():
        assert changes["window"] < 0.01
        assert changes["max_centroid_difference_eV"] < 1e-8
