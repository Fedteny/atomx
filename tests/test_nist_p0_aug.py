"""Independent sign, angular, grid and normalization checks for KLL self-energy."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from atomx.embedding.charge_transfer_multiplet import gaunt
from atomx.properties.transitions.auger_dispersion import (
    kll_angular,
    retarded_self_energy,
)
from docs.nist_p0 import aug


@pytest.mark.parametrize("pole", [0.1, 1.0, 1.7])
def test_constant_and_linear_spectral_density(pole):
    t, w = np.polynomial.legendre.leggauss(8)
    t += 1
    for slope in [0.0, 0.8]:
        gamma = 0.5 + slope * t
        shell = 0.5 + slope * pole
        actual = retarded_self_energy(
            t, gamma, w, shell=pole, on_shell_width=shell, cutoff=2.0
        )
        expected = (shell * np.log(pole / (2 - pole)) - 2 * slope) / (2 * np.pi)
        assert actual.real == pytest.approx(expected, abs=2e-14)
        assert actual.imag == -shell / 2


@pytest.mark.parametrize(
    "bad",
    [
        dict(kinetic=[0.8, 0.2]),
        dict(kinetic=[0.3, 0.5]),
        dict(widths=[0.1, -0.5]),
        dict(widths=[np.nan, 0.0]),
        dict(shell=-0.1),
        dict(shell=1.0),
        dict(weights=[0.2, 0.5]),
        dict(on_shell_width=-1.0),
    ],
)
def test_invalid_mesh_or_pole(bad):
    args = dict(
        kinetic=[0.2, 0.8],
        widths=[0.1, 0.2],
        weights=[0.5, 0.5],
        shell=0.5,
        on_shell_width=0.15,
        cutoff=1.0,
    )
    with pytest.raises(ValueError):
        retarded_self_energy(**(args | bad))


def ls_sum(la, lb, direct, exchange):
    """Uncoupled spatial orbitals and explicit spin deltas, no jj algebra."""

    def spinors(l):
        return list(product(range(-l, l + 1), (-1, 1)))

    norm = 0.0
    for a, b in product(spinors(la), spinors(lb)):
        if la == lb and a >= b:
            continue
        ma, sa = a
        mb, sb = b
        for mh, le in product((-1, 1), range(3)):
            me = ma + mb
            if abs(me) > le:
                continue
            v = 0.0
            if sa == mh:
                v += (
                    direct
                    * (-1) ** ma
                    * gaunt(0, 0, la, la, ma)
                    * gaunt(le, me, la, lb, mb)
                )
            if sb == mh:
                v -= (
                    exchange
                    * (-1) ** mb
                    * gaunt(0, 0, lb, lb, mb)
                    * gaunt(le, me, lb, la, ma)
                )
            norm += v * v / 2
    return norm


@pytest.mark.parametrize(
    "la,lb,x,y",
    [
        (0, 0, 1.0, 1.0),
        (1, 1, 0.7, 0.7),
        (0, 1, 0.9, -0.6),
        (0, 1, 0.9, 0.6),
    ],
)
def test_recoupling_of_filled_s_and_p_subshells(la, lb, x, y):
    kappa = {0: [-1], 1: [1, -2]}
    norm = 0.0
    for ka, kb in product(kappa[la], kappa[lb]):
        if la == lb and ka > kb:
            continue
        for coeff in kll_angular(ka, kb).values():
            norm += np.sum((coeff @ [x, y]) ** 2)
    assert norm == pytest.approx(ls_sum(la, lb, x, y), abs=1e-14)


def test_same_orbitals_and_reversed_labels():
    assert np.sum((kll_angular(-1, -1)[-1] @ [1.0, 1.0]) ** 2) == pytest.approx(1.0)
    for k, c in kll_angular(1, -2).items():
        actual = np.sum((c @ [0.5, 0.2]) ** 2)
        assert actual == pytest.approx(
            np.sum((kll_angular(-2, 1)[k] @ [0.2, 0.5]) ** 2)
        )
    with pytest.raises(ValueError):
        kll_angular(-1, 2)


def archive():
    return json.loads(Path(aug.__file__).with_suffix(".json").read_bytes())


def test_all_archived_channels():
    data = archive()
    # Rebuild the convergence gates and the experimental comparison.
    rechecked = aug.report(data["cases"])
    assert rechecked["summary"] == data["summary"]
    assert rechecked["references"] == data["references"]
    for file in (
        "docs/nist_p0/aug.py",
        "src/atomx/properties/transitions/auger_dispersion.py",
    ):
        assert data["sources"][file] == rechecked["sources"][file]
    for name, result in data["summary"].items():
        element, orb, model = name.split("_")
        run = data["cases"][element]["120"]
        main = run[orb]["main"]
        limit = 8192 if element == "Ar" else 2048
        grid = data["meshes"][str(limit)]
        e, w = aug.quadrature(24, extend=limit == 8192)
        np.testing.assert_allclose(e, grid["energy_Ha"], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(w, grid["weights_Ha"], atol=1e-12, rtol=1e-12)
        assert main["gram_error"] < 1e-7
        assert result["numerical_pass"]
        for key, row in main["models"][model]["channels"].items():
            s = row["sigma"]
            # Re-integrate in eV rather than atomic units.
            sigma = retarded_self_energy(
                e * aug.HARTREE_EV,
                main["gamma_eV"][key],
                w * aug.HARTREE_EV,
                shell=row["kinetic_eV"],
                on_shell_width=s["width_eV"],
                cutoff=limit * aug.HARTREE_EV,
            )
            assert sigma.real == pytest.approx(s["hole_real_eV"], abs=1e-10)
            assert -sigma.real == pytest.approx(s["electron_real_eV"], abs=1e-10)
            assert sigma.imag == s["hole_imag_eV"]
            for k in ("hole_real_eV", "width_eV"):
                assert s[k] == pytest.approx(
                    sum(v[k] for v in row["by_kappa"].values()), abs=1e-10
                )


def test_missing_pair_rejected():
    cases = archive()["cases"]
    cases["Ne"]["120"]["neutral"]["main"]["models"]["frozen"]["channels"].popitem()
    with pytest.raises(ValueError, match="incomplete"):
        aug.assess(cases)


def test_live_neon_on_shell():
    ground, info = aug.solve("Ne", 120, ())
    case = archive()["cases"]["Ne"]["120"]
    assert info["energy_Ha"] == pytest.approx(case["ground"]["energy_Ha"], abs=1e-8)
    grid = aug.radial(ground, 0.2, 16)
    pair = (aug.L[0], aug.L[1])
    saved = case["neutral"]["main"]["models"]["frozen"]["channels"][aug.label(pair)]
    energy = -info["orbital_Ha"][aug.LABELS[aug.K]] + sum(
        info["orbital_Ha"][aug.LABELS[a]] for a in pair
    )
    assert energy * aug.HARTREE_EV == pytest.approx(saved["kinetic_eV"], abs=1e-6)
    continuum = aug.channel(grid, pair, np.array([energy]), 2000, "Ne")
    for k, (g, _) in continuum.items():
        assert g[0] * aug.HARTREE_EV == pytest.approx(
            saved["by_kappa"][str(k)]["width_eV"], abs=1e-8
        )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Ne KLL and K edge still outside experimental error bars",
)
def test_ne_experiment():
    result = archive()["summary"]["Ne_hole_relaxed"]
    assert (result["width_pass"], result["threshold_pass"]) == (True, True)


def test_field_sensitivity_is_resolved():
    case = archive()["cases"]["Ne"]["120"]
    control = case["neutral_hartree_control"]
    low, high = (aug.extract(control[str(n)]["models"]["frozen"]) for n in (12, 24))
    primary = aug.extract(case["neutral"]["main"]["models"]["frozen"])
    assert np.max(np.abs(high - low)) < 1e-3
    assert high[0, 1] - primary[0, 1] > 1e-3
    assert high[0, 0] - primary[0, 0] > 1e-3
