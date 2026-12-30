"""Cross-check the pinned finite-q model, independent archive and score gates."""

import json

import numpy as np
import pytest

from scripts import cu_k_intrinsic as loss
from scripts import cu_k_solid as solid
from scripts import tier2_cu_predict as cu

HERE = cu.TF_COMPACT.parent


def test_propagation_from_optical_poles_and_crystal_inputs():
    scf = json.loads(loss.SCF.read_text())["scf"]["1"]
    kf, w, g = loss.poles(32)
    result = solid.propagation(
        cu.GRID,
        scf["inner_eV"] / loss.constants.HARTREE_EV,
        poles=(w, g),
        interstitial_electrons=scf["interstitial_electrons"],
        dispersion="thomas_fermi",
    )
    assert result["kf"] == kf
    doc = json.loads(cu.TF_COMPACT.read_text())
    assert doc["model"] == "ip16_32_tf"
    for key in ("p", "electronic", "core"):
        np.testing.assert_allclose(result[key], doc[key], rtol=0, atol=1e-10)
    assert np.all(result["sigma_Ha"].imag <= 0)
    with pytest.raises(ValueError, match="optical poles"):
        solid.propagation(cu.GRID, 0.25, dispersion="thomas_fermi")


def test_frozen_tf_identity_and_numerical_refinement(tmp_path):
    source = json.loads((HERE / "tf32.json").read_text())
    data = json.loads((HERE / "report.json").read_text())
    assert cu.foil.sha256(cu.TF_COMPACT) == cu.TF_SHA256
    assert source["sha256"] == cu.TF_IDENTITY["source_sha256"]
    assert data["live"]["metadata"]["original_npz_sha256"] == source["sha256"]
    (xyz, k, d, eta), _ = cu.inputs(cu.TF_COMPACT)
    (_, old_k, old_d, old_eta), _ = cu.inputs(cu.COMPACT)
    assert xyz.shape == (177, 3)
    assert not np.array_equal(k, old_k)
    assert not np.array_equal(eta, old_eta)
    for site in (0, 1, -1):
        assert not np.array_equal(d[:, site], old_d[:, site])
    # A copied tag with the old numerical payload cannot select the new model.
    altered = tmp_path / "fake.json"
    altered.write_bytes(cu.COMPACT.read_bytes().replace(b'"ip16_32"', b'"ip16_32_tf"'))
    with pytest.raises(ValueError, match="digest"):
        cu.inputs(altered)
    endpoints = []
    for n in (32, 64):
        path = HERE / f"tf{n}.csv"
        assert cu.foil.sha256(path) == data["inputs"][path.name]
        table = np.loadtxt(path, delimiter=",", skiprows=1).reshape(-1, 61, 8)
        np.testing.assert_array_equal(table[:, :, 4] + table[:, :, 5], table[:, :, 6])
        endpoints.append(table[[0, -1], :, 6])
    delta = abs(endpoints[0] - endpoints[1]).max(axis=1)
    np.testing.assert_allclose(delta, data["bins_delta_chi"], rtol=0, atol=1e-13)
    assert delta.max() < 0.005


def test_experimental_decision_is_not_an_amplitude_rescaling():
    data = json.loads((HERE / "report.json").read_text())
    assert data["accepted"]
    assert all(all(checks.values()) for checks in data["criteria"].values())
    assert max(data["live"]["max_abs"].values()) <= 1e-9
    for case, row in data["scores"].items():
        a, b, c = row["atomx"], row["feff"], row["previous"]
        assert a["R"] < min(b["R"], c["R"])
        assert a["high_R"] < min(b["high_R"], c["high_R"])
        for key, other in [("feff", b), ("previous", c)]:
            s = data["high_k_decomposition"][case][key]
            assert s["delta_angle"] + s["delta_amplitude"] == pytest.approx(
                a["high_R"] - other["high_R"], abs=1e-12
            )
    # The high-k amplitude remains too large even where R is better.
    high = data["scores"]["293"]
    assert high["atomx"]["high_amplitude"] > high["feff"]["high_amplitude"] > 1
