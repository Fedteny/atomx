"""Hold the lattice, radii, and gas reference fixed in the direction test."""

import numpy as np
import pytest

from atomx.reference_data import spectra
from docs.branch_physics import ce_angles, ce_cage, ce_host, ce_ion, transfer
from scripts import experimental_spectra


def test_change_only_the_declared_coordinates():
    with pytest.raises(ValueError, match="geometry"):
        ce_angles.geometry("E")
    for name in ce_angles.CASES:
        xyz = ce_angles.geometry(name)
        host = ce_host.geometry(len(name) > 1)
        for a, b in zip(xyz[:4], host[:4], strict=True):
            np.testing.assert_array_equal(a, b)
        new = xyz[4]
        np.testing.assert_array_equal(new[8:], host[4][8:])
        if name.endswith("_dir"):
            np.testing.assert_allclose(
                np.linalg.norm(new[:8], axis=1),
                np.linalg.norm(host[4][:8], axis=1),
                rtol=0,
                atol=1e-13,
            )
            raw = ce_cage.oxygen(name[0])
            np.testing.assert_allclose(np.cross(raw, new[:8]), 0, rtol=0, atol=1e-13)
            assert np.all(np.sum(raw * new[:8], axis=1) > 0)
        elif len(name) == 1:
            np.testing.assert_array_equal(new[:8], ce_cage.oxygen(name))


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    lib = pytest.importorskip("pyscf.lib")
    db = tmp_path_factory.mktemp("angles") / "obs.sqlite"
    spectra.create(db, experimental_spectra.records())
    with lib.with_omp_threads(1):
        atom = ce_ion.solve(50, 16, 800.0)
        assert atom[-1]["all_lines_within_one_percent"]
        runs = [ce_angles.evaluate(k, atom[:3]) for k in ("control", "B_dir")]
    obs = transfer.observations(db)
    return [transfer._score_pair(x["mean_field"]["bands_cm1"], obs) for x in runs]


@pytest.mark.parametrize("scan", [transfer.PRIMARY, transfer.SECOND])
def test_angular_response_at_registered_basis(pair, scan):
    base, new = [x[scan] for x in pair]
    assert np.all(np.abs(new["relative"]) < np.abs(base["relative"]))
    assert abs(new["spacing_error_cm1"]) < abs(base["spacing_error_cm1"])


@pytest.mark.parametrize("scan", [transfer.PRIMARY, transfer.SECOND])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Second band still too low at fixed B directions",
)
def test_both_bands(pair, scan):
    assert np.max(np.abs(pair[1][scan]["relative"])) < 0.01
