"""Live optical transfer of a coupled CeO8 cluster, including the failures."""

import json
from pathlib import Path

import numpy as np
import pytest

from atomx.reference_data import spectra
from docs.branch_physics import (
    ce_gamma,
    ce_host,
    ce_modes,
    ce_relax,
    ce_tdhf,
    ce_vertex,
    transfer,
)
from scripts import experimental_spectra

pytest.importorskip("pyscf")
from pyscf import lib


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    db = tmp_path_factory.mktemp("vertex") / "measured.sqlite"
    spectra.create(db, experimental_spectra.records())
    with lib.with_omp_threads(1):
        return ce_vertex.evaluate(db)


def test_correct_basis_and_poles(full):
    old = json.loads(Path(ce_host.__file__).with_suffix(".json").read_text())[
        "results"
    ]["svp"]
    ce_vertex._match(full, old)
    assert full["ion"]["all_lines_within_one_percent"]
    assert full["cluster"]["irrep_sizes"] == [1710] * 4
    assert full["cluster"]["n_dipole"] == 480
    assert full["cluster"]["zero"]["onset"]["residual_Ha"] < 1e-8
    for key in ("gas", "cluster"):
        x = full[key]
        assert x["mode_residual"] < 1e-8 and x["zero_error_Ha"] < 1e-10
        assert x["pole_margin_Ha"] > 0
        assert sum(len(m["root_Ha"]) for m in x["dyson"]) == 12
        for m in x["dyson"]:
            assert max(m["residual_Ha"]) < 1e-12
            assert min(m["quasiparticle_weight"]) > 0
            assert max(m["quasiparticle_weight"]) <= 1
            assert m["central_metric_lower_bound"] > 0
    for op in full["differential_Ha"].values():
        np.testing.assert_allclose(op, np.transpose(op), rtol=0, atol=1e-11)
    assert full["increments_cm1"]["exchange"]["difference"] < 0
    assert full["increments_cm1"]["vertex"]["difference"] < 0
    for name, route in full["routes"].items():
        if name != "relaxed":
            f = route["oscillator_strength"]
            assert len(f) == 5 and min(f) > 0 and np.isfinite(f).all()
        else:
            assert "oscillator_strength" not in route
            diff = np.array(full["relaxation"]["differential_Ha"])
            from atomx.constants import HARTREE_CM1

            np.testing.assert_allclose(
                np.array(route["bands_cm1"])
                - full["routes"]["mean_field"]["bands_cm1"][:2],
                (diff[1:] - diff[0]) * HARTREE_CM1,
                rtol=0,
                atol=1e-8,
            )


@pytest.mark.parametrize("scan", [transfer.PRIMARY, transfer.SECOND])
@pytest.mark.parametrize("method", ["gamma", "dyson", "relaxed"])
@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Absolute Ce:YAG bands remain too high"
)
def test_crystal_gate(full, method, scan):
    assert max(abs(np.asarray(full["routes"][method][scan]["relative"]))) < 0.01


def test_no_cross_radius_reuse_or_truncated_closure():
    with lib.with_omp_threads(1):
        gas, mf, _ = ce_host.environment(True, True, "6-31g")
        pol, bath, _ = ce_modes.polarize(mf, 0.5)
        with pytest.raises(ValueError, match="stationary"):
            ce_modes.exterior(pol, bath, 0.75, True)
        with pytest.raises(ValueError, match="stationary"):
            ce_modes.exterior(pol, None, None, True)
        with pytest.raises(ValueError, match="fields differ"):
            ce_modes.exterior(pol, -bath, 0.5, True)
        gas.mo_coeff = gas.mo_coeff[:, :-1]
        gas.mo_occ = gas.mo_occ[:-1]
        gas.mo_energy = gas.mo_energy[:-1]
        active = gas.mo_coeff[:, gas.mo_occ == 0][:, :1]
        for method in (ce_gamma, ce_tdhf):
            with pytest.raises(ValueError, match="complete"):
                method.terms(gas, active)
        with pytest.raises(ValueError, match="complete"):
            ce_relax._Frame(gas, active, None)
