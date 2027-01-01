"""Check the periodic defect, atom tracking, source identities and image selection."""

import hashlib
import json
from copy import deepcopy

import numpy as np
import pytest

from atomx.properties.transitions.la_radial import ewald
from docs.branch_physics import (
    ce_bath,
    ce_defect,
    ce_environment,
    ce_host,
    ce_structure,
)


@pytest.mark.parametrize("coord,count", [("octahedral", 6), ("tetrahedral", 4)])
def test_periodic_region_and_bath(coord, count, tmp_path):
    data = json.loads(ce_defect.FILE.read_text())
    input_file = tmp_path / "initial.json"
    ce_structure.dump(input_file, ce_structure.inputs())
    assert (
        hashlib.sha256(input_file.read_bytes()).hexdigest()
        == data["source"]["input_sha256"]
    )
    shape, info = ce_defect.lattice(data, coord)
    cell, sites, q, old, xyz, atoms = shape
    assert len(np.unique(sites, axis=0)) == 160 and sum(q) == 0
    i = info["site_index"]
    assert atoms[i] == "Al" and len(info["Mg_O_A"]) == count
    np.testing.assert_allclose(sites[q == 2][0], xyz[i], atol=1e-12)
    pos = np.asarray(data["structures"][coord]["positions_A"])
    # Full 27-image lattice, independent of relative cell wrapping in lattice().
    offsets = (np.indices((3, 3, 3)).reshape(3, -1).T - 1) * cell * ce_host.ANGSTROM
    for a, name, n in ((4, "Ce_O_A", 8), (2, "Mg_O_A", count)):
        centre = pos[np.flatnonzero(q == a)[0]]
        distances = np.linalg.norm(pos[q == -2, None] + offsets - centre, axis=-1)
        np.testing.assert_allclose(
            np.sort(info[name]), np.sort(distances.ravel())[:n], rtol=0, atol=1e-12
        )
    r = ewald(
        [cell] * 3, sites, q, np.vstack((np.zeros(3), old)), *ce_environment._EWALD
    )
    assert sorted(r.charges[r.omit]) == [-2] * 8 + [2] + [3] * 13 + [4]
    bath = ce_bath._centers(cell, sites, q, old[:8], 0.75)
    assert np.min(np.linalg.norm(bath[:, None] - old[None, :8], axis=-1)) > 1.0
    moved = deepcopy(data)
    moved["structures"][coord]["positions_A"] = (pos + [1.0, -2.0, 3.0]).tolist()
    shifted = ce_defect.lattice(moved, coord)[0][1]
    np.testing.assert_allclose(shifted, sites, atol=1e-12, rtol=0)
    with pytest.raises(ValueError, match="nonstationary"):
        moved["structures"][coord]["forces_eV_A"][0][2] = 1.0
        ce_defect.lattice(moved, coord)
    with pytest.raises(ValueError, match="species"):
        data["structures"][coord]["symbols"][int(np.flatnonzero(q == 2)[0])] = "Al"
        ce_defect.lattice(data, coord)


def test_pristine_and_ce_only_controls():
    data = json.loads(ce_defect.FILE.read_text())
    for case in ("host", "Ce"):
        shape, _ = ce_defect.lattice(data, case)
        np.testing.assert_array_equal(shape[2], ce_host.geometry(False)[2])
    with pytest.raises(ValueError, match="compensated"):
        ce_defect.solve("host")
