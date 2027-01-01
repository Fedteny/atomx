import json
from pathlib import Path

import numpy as np
import pytest

from docs.branch_physics import ce_defect
from docs.branch_physics import ce_valence as bv


def snapshot():
    return json.loads(Path(bv.__file__).with_suffix(".json").read_bytes())


@pytest.mark.parametrize("case", bv.CASES)
def test_joint_radial_jacobian_and_force(case):
    state = json.loads(bv.FILE.read_bytes())
    cc = bv.Sums(case, state["initial"])
    x = np.array(state["structures"][case]["positions_A"])
    rng = np.random.default_rng(997)
    d = rng.normal(size=x.shape)
    v, jac = cc.evaluate(x)
    fd = (cc.evaluate(x + 1e-6 * d)[0] - cc.evaluate(x - 1e-6 * d)[0]) / 2e-6
    np.testing.assert_allclose(fd, jac @ d.ravel(), atol=2e-9, rtol=1e-8)
    np.testing.assert_allclose(cc.audit(x + 2.7), v, atol=1e-12)
    assert max(abs(v - cc.target)) > 0.1
    cc.adjust_positions(None, x)
    np.testing.assert_allclose(cc.audit(x), cc.target, rtol=0, atol=1e-10)
    tangent, lm = cc.project(x, d)
    _, j = cc.evaluate(x)
    np.testing.assert_allclose(j @ tangent.ravel(), 0, atol=1e-12)
    np.testing.assert_allclose((d - tangent).ravel(), j.T @ lm, atol=1e-13)
    x[cc.bonds[0][2][0], 0] += cc.box
    with pytest.raises(ArithmeticError, match="image"):
        cc.audit(x)


def test_valence_lattice_and_normal_component():
    data = snapshot()
    constrained = bv.checked(data)
    for name, row in data["structures"].items():
        _, info = ce_defect.lattice(constrained, name)
        assert info["max_force_eV_A"] < 0.01
        assert np.max(np.linalg.norm(row["physical_forces_eV_A"], axis=1)) > 0.01
        assert row["cost_eV"] > 0
        assert row["final_eV"] <= row["initial_eV"]
    data["structures"]["octahedral"]["physical_forces_eV_A"][3][2] += 1e-5
    with pytest.raises(ValueError, match="nonstationary"):
        bv.checked(data)
    data = snapshot()
    data["source"]["parameters_A"]["Ce3"][0] += 1e-4
    with pytest.raises(ValueError, match="incompatible"):
        bv.checked(data)


def test_static_valence_bands_use_both_constrained_endpoints(tmp_path):
    from docs.branch_physics import ce_multid as md
    from docs.branch_physics import ce_valence_bands as bands
    from scripts.experimental_sources import ce_efg, ce_mg

    data = json.loads(Path(bands.__file__).with_suffix(".json").read_bytes())
    db = tmp_path / "observations.sqlite"
    assert data["studies"] == {"paterek": ce_efg.build(db), "zapadlik": ce_mg.read(db)}
    obs = md.ce_vertex.score(data["ion"], db)
    base = json.loads(md.BASE.read_bytes())
    assert data["check_ion"] == md.ce_speed.check_ion(data["ion"], base["ion"])
    _, g = ce_defect.lattice(bv.checked(snapshot()), "Ce")
    assert data["source"]["screened_basis"] is None
    assert tuple(data["results"]) == md.ce_oxygen.BASIS
    for key, row in data["results"].items():
        assert g["Ce_O_A"] == row["geometry"]["Ce_O_A"]
        assert row["polarization"]["oxygen_count"] == 164
        ghost = row["ghost"]["reference"]
        host = row["cluster"]["reference"]
        assert ghost["electrons"] == 26 and host["electrons"] == 106
        for part in ("naux", "nao"):
            assert host[part] == ghost[part]
        for end in (ghost, host):
            assert end["gradient_Ha"] < 1e-6
        assert set(row["bands"]) == {"dressed", "radial1", "radial2", "radial3"}
        for y in row["bands"].values():
            assert len(y["oscillator_strength"]) == len(y["bands_cm1"]) == 5
            assert min(y["oscillator_strength"]) >= 0 and y["min_d_weight"] > 0.5
            expected = md.ce_precision.score(y["bands_cm1"], obs, data["studies"])
            assert expected == {k: y[k] for k in expected}
        if key in base["controls"]:
            old = base["controls"][key]
            assert old["bath"]["oxygen_count"] == 160
            assert np.all(
                np.subtract(
                    row["bands"]["dressed"]["bands_cm1"][:2],
                    old["bands"]["counterpoise"]["bands_cm1"][:2],
                )
                > 0
            )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="constrained Ce site still misses the two bands together",
)
def test_valence_radial_three_shells_experiment():
    from docs.branch_physics import ce_valence_bands as bands

    data = json.loads(Path(bands.__file__).with_suffix(".json").read_bytes())
    result = data["results"]["def2-qzvp"]["bands"]["radial3"]
    assert (
        max(
            abs(x)
            for k in ("paterek", "yag-xu-2007", "yag-assylbayev-2025")
            for x in result[k]["relative"]
        )
        < 0.01
    )
