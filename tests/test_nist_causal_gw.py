"""Independent response, pole and bare-operator tests of the Dirac GW-BSE chain."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from atomx.methods import rpa, spinor_sigma
from atomx.methods import spinor_bse as bse
from atomx.methods import spinor_gw as gw
from docs.nist_causal import gw as run
from docs.nist_causal import gw_score as score
from docs.non_xas import xes


def test_symmetric_solver():
    a = np.array([[1.0, -0.2], [-0.2, 2.0]])
    b = np.array([[0.1, 0.15], [0.15, -0.2]])
    d = np.array([-0.2, 0.9])
    s = bse.solve(a, b, d)
    omega, x, y = rpa.solve_symmetric_rpa(a, b)
    np.testing.assert_allclose(s.omega, omega, atol=1e-13)
    np.testing.assert_allclose(
        s.strength, 2 / 3 * omega * (d @ (x + y)) ** 2, atol=1e-13
    )
    assert s.alpha(0) == pytest.approx(2 / 3 * d @ np.linalg.solve(a + b, d))
    assert s.alpha(1 + 0.01j).imag > 0
    with pytest.raises(ValueError):
        s.alpha(-0.1j)
    with pytest.raises(np.linalg.LinAlgError):
        bse.solve(a, 3 * a, d)
    with pytest.raises(ValueError):
        bse.solve(np.triu(a), b, d)


def test_retarded_dyson():
    v = np.array([[1.0, -0.22], [-0.22, 0.5]])
    gap = np.array([0.3, 1.6])
    s = gw.modes(gap, v)
    for z in (0.0, 0.8 + 0.01j, 0.3j):
        reference = np.linalg.inv(np.diag((z**2 - gap**2) / (2 * gap)) - v)
        np.testing.assert_allclose(s.response(z), reference, atol=1e-13)
    with pytest.raises(ValueError):
        s.response(s.omega[0])
    with pytest.raises(ValueError):
        gw.modes(-gap, v)
    with pytest.raises(ValueError):
        gw.PoleSum(gap, -gap)


def test_reduced_hartree():
    for args in (
        (1, -1, -2, -1),
        (-2, -1, 2, -2),
        (-2, -1, -1, 1),
        (-2, -2, -1, -1),
        (1, -2, -1, -2),
        (2, -1, -3, -1),
    ):
        for k in range(4):
            value = (
                gw.reduced_C_jj(*args[:2], k)
                * gw.reduced_C_jj(*args[2:], k)
                / (2 * k + 1)
            )
            if value:
                ad, _, bd, _ = rpa._ph_angular(*args, 2 * k)
                assert dict(ad)[k] == pytest.approx(value)
                assert dict(bd)[k] == pytest.approx(value)


@pytest.fixture(scope="module")
def helium():
    return bse.dipole(run.parent(2, 60), lmax=2, roots=10, save_holes=((1, -1),))


def test_pole_residues_and_bare_operators(helium):
    s = helium.screening
    f = helium.reference
    p = s.poles[0]
    assert np.min(p.weights) >= 0
    sig, der = p.at(f.energies[0])
    assert sig == pytest.approx(s.sigma[0])
    assert 1 / (1 - der) == pytest.approx(s.residue[0])
    assert p.at(0.3 + 0.02j)[0].imag <= 0
    assert np.all((s.residue > 0) & (s.residue <= 1))
    table = dict(zip(f.keys, f.spinors, strict=True))
    solution = rpa.solve_rpa(
        table,
        f.cache.bsp_data,
        dict(zip(f.keys, f.energies, strict=True)),
        f.occupied,
        f.virtuals,
        2,
        -1,
    )
    omega, x, y = solution.omega_au, solution.X, solution.Y
    np.testing.assert_allclose(helium.tdhf.omega, omega, atol=1e-9)
    d = rpa._dipole_vector(helium.pairs, table, f.cache.bsp_data)
    np.testing.assert_allclose(
        helium.tdhf.strength, 2 / 3 * omega * (d @ (x + y)) ** 2, atol=1e-10
    )


def test_screening_against_dense_inverse(helium):
    f = helium.reference
    for k, (lookup, w, hh, pp) in helium.screening.blocks.items():
        pairs = list(lookup)
        v = f.density(pairs)
        c = np.array(
            [gw.reduced_C_jj(f.keys[p][1], f.keys[h][1], k) for p, h in pairs]
        ) / np.sqrt(2 * k + 1)
        rho = c[:, None] * v
        field = gw._fields(rho, f.cache.get_coulomb_factors(k))
        kernel = (
            np.diag([f.energies[p] - f.energies[h] for p, h in pairs])
            + 2 * rho @ field.T
        )
        response = -2 * np.linalg.inv(kernel)
        np.testing.assert_allclose(
            w, (v @ field.T) @ response @ (field @ v.T), atol=1e-11
        )
        if hh:
            proj = (
                (f.density(list(pp)) @ field.T)
                @ response
                @ (field @ f.density(list(hh)).T)
            )
            np.testing.assert_allclose(list(pp.values()), proj, atol=1e-11)


def test_nonlocal_covariance(helium):
    f = helium.reference
    x = spinor_sigma.matrix(f, (0,), f.energies[0])
    assert x.sigma[0, 0] == pytest.approx(helium.screening.sigma[0])
    indices = [i for i, (_, k) in enumerate(f.keys) if k == 1][:3]

    def at(z):
        return spinor_sigma.matrix(f, indices, z, tile=3)

    z = 0.1 + 0.04j
    a = at(z)
    assert np.linalg.eigvalsh(-a.sigma.imag).min() > -1e-13
    fd = (at(z + 1e-5).sigma - at(z - 1e-5).sigma) / 2e-5
    np.testing.assert_allclose(fd, a.derivative, rtol=1e-7, atol=1e-11)
    signs = np.ones(len(f.keys))
    signs[indices[0]] = -1
    rotated = replace(f, spinors=f.spinors * signs[:, None, None])
    t = spinor_sigma.matrix(rotated, indices, z)
    np.testing.assert_allclose(
        t.sigma, a.sigma * np.outer(signs[indices], signs[indices]), atol=1e-12
    )
    b = bse._dipole(rotated, ())
    np.testing.assert_allclose(b.bse.strength, helium.bse.strength, atol=1e-12)
    with pytest.raises(ValueError):
        spinor_sigma.matrix(f, (0, indices[0]), z)
    with pytest.raises(ValueError):
        spinor_sigma.matrix(f, indices, -1j)


def test_archive():
    r = score.scores()
    assert r == score.load("gw_score")
    assert r["metrics"]["bse"]["win"] == 19 and len(r["table"]) == 20
    for v in r["drifts"].values():
        assert v["bse"]["eV"] < 0.01 and v["bse"]["f"] < 0.001
    for row in score.load("gw")["cases"]:
        assert row["gram"] < 1e-7 and row["undamped"] < 1e-8
        assert max(max(t[2:]) for t in row["screening"].values()) < 1e-7
        for k in score.METHODS:
            assert row[k]["defect"] < 1e-7
    g = score.load("gw_gto")
    assert g["sha"] == xes.digest(run.HERE / "gw_gto.py")
    f = g["cases"]["expanded"]["tdhf"]["strength"][0]
    assert abs(f - score.load("gw")["cases"][0]["tdhf"]["strength"][1]) < 0.001
    box = score.load("gw_box")
    assert box["kernel"] == xes.digest(Path(spinor_sigma.__file__))
    assert (
        box["sha"] == xes.digest(run.HERE / "gw_box.py")
        and box["sources"] == run.sources()
    )
    assert np.ptp([row["full"]["strength"][1] for row in box["runs"]]) < 1e-6


@pytest.mark.xfail(
    strict=True, reason="diagonal G0W0-BSE oscillator strengths lag TDHF"
)
def test_recommended_strengths():
    s = score.load("gw_score")["metrics"]
    assert s["bse"]["strength_mae"] < s["tdhf"]["strength_mae"]


def test_saved_poles_accept_one_shot_iterables(helium):
    f = helium.reference
    assert gw.screen(f, (0,), save_poles=iter([0])).poles.keys() == {0}
    assert bse._dipole(f, iter(f.occupied)).screening.poles.keys() == {0}
    for invalid in (True, 0.0, -1, len(f.keys)):
        with pytest.raises(ValueError):
            gw.screen(f, (invalid,))
    for pair in ((0, -1), (0, len(f.keys)), (0, 1.5)):
        with pytest.raises(ValueError):
            f.density([pair])


def test_matched_timings():
    from docs.nist_causal import gw_perf

    warm = score.load("gw_perf")
    wall = score.load("gw_wall")
    assert wall["sources"] == warm["sources"] == run.sources()
    assert warm["sha"] == wall["vertex"] == xes.digest(run.HERE / "gw_perf.py")
    assert wall["sha"] == xes.digest(run.HERE / "gw_wall.py")
    assert "".join(row["tag"] for row in wall["runs"]) == "ABBABAAB"
    assert "".join(row[0] for row in warm["runs"]) == "ABABBABAAB"
    first = warm["runs"][0][1]
    for row in [r["observables"] for r in wall["runs"]] + [r[1] for r in warm["runs"]]:
        assert gw_perf.compare(first, row) < 1e-8


def test_multihole_e1():
    ne = score.load("gw_neon")
    assert (
        ne["sha"] == xes.digest(run.HERE / "gw_neon.py")
        and ne["sources"] == run.sources()
    )
    rows = ne["runs"]
    assert [x["mesh"] for x in rows] == [
        [80, 3],
        [80, 4],
        *[[100, i] for i in range(4, 10)],
    ]
    for row in rows:
        for trace in row["holes"]:
            assert sum(trace.values()) == pytest.approx(1.0)
        assert row["bse"]["defect"] < 1e-7
    previous, current = [score.lines(x, True) for x in rows[-2:]]
    a, b = [np.array(v["bse"]["eV"]) for v in (previous, current)]
    target = np.array([r["eV"] for r in score.observed()[10]])
    assert max(abs(b - a)) < 0.01
    assert np.all(abs(b - target) < abs(current["tdhf"]["eV"] - target))


def test_sensitivity():
    known = [
        row["improvement_at_endpoints_eV"]
        for row in score.scores()["table"]
        if row["unc"]
    ]
    assert len(known) == 8
    assert sum(min(v) > 0 for v in known) == 6
