"""Physical contracts, data identity and the held-open La RIXS accuracy gate."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from atomx.angular.clebsch import clebsch_gordan as cg
from atomx.angular.coefficients import ckm
from atomx.angular.recoupling import lj_from_kappa
from atomx.embedding.charge_transfer_multiplet import gaunt
from docs.non_xas import rixs

SCRIPT = Path(rixs.__file__)
REPORT = json.loads(SCRIPT.with_suffix(".json").read_bytes())


@pytest.mark.parametrize(
    "ki,kf", [(1, 2), (1, -3), (-2, 2), (-2, -3), (-3, 3), (2, 3), (-3, -4)]
)
def test_grant_to_ls_phase_from_orbital_gaunt(ki, kf):
    for sign in (1, -1):  # large and small components
        li, ji = lj_from_kappa(sign * ki)
        lf, jf = lj_from_kappa(sign * kf)
        for mi in range(-ji, ji + 1, 2):
            for mf in range(-jf, jf + 1, 2):
                q = (mf - mi) // 2
                if abs(q) > 1:
                    continue
                orbital = sum(
                    cg(2 * li, mi - s, 1, s, ji, mi)
                    * cg(2 * lf, mf - s, 1, s, jf, mf)
                    * gaunt(lf, (mf - s) // 2, 1, li, (mi - s) // 2)
                    for s in (1, -1)
                )
                assert (-1) ** ((ji + jf) // 2 + 1) * ckm(
                    kf, mf, ki, mi, 1, 2 * q
                ) == pytest.approx(orbital, abs=2e-14)


def test_spectator_must_match_kappa_and_radial_state_before_interference():
    p, r, c, h = (100, 3), (101, 3), (4, 2), (5, -2)
    radial = {(h, c): 1.0}
    mid = {(p, c): 1.0, (r, c): 1j}
    one = rixs.emission(mid, {(p, h): 1.0}, radial, 1)
    assert one[0] > 0
    np.testing.assert_allclose(one / one.sum(), [0.5, 0, 0.5], atol=1e-14)
    np.testing.assert_allclose(
        rixs.emission(mid, {(p, h): 1.0, (r, h): 1j}, radial, 1), 4 * one
    )
    np.testing.assert_allclose(
        rixs.emission(mid, {(p, h): 1.0, (r, h): -1j}, radial, 1), 0, atol=1e-24
    )
    for wrong in [(100, -4), (102, 3)]:
        assert not rixs.emission(mid, {(wrong, h): 1.0}, radial, 1).any()


def test_large_component_projection_includes_metric_and_cross_terms():
    p, r, h = (100, 3), (101, 3), (5, -2)
    orbitals = {p: ([1, 0],), r: ([0, 1],), h: ([1, 0],)}
    metric = np.array([[1.0, 0.2], [0.2, 1.0]])
    for sign in (-1, 1):
        weight = rixs.ls_weights(
            orbitals, metric, {(p, h): 0.5, (r, h): 0.5 * sign}, 1, 1
        )
        assert weight["3D"] == pytest.approx(0.5 + 0.1 * sign)


def test_fail_closed_on_metadata_missing_or_changed_samples():
    rows = list(rixs.films(rixs.records()).values())
    meta, x, y = rows[0]
    with pytest.raises(ValueError, match="missing"):
        rixs.films(rows[1:])
    with pytest.raises(ValueError, match="wrong"):
        rixs.films([(dict(meta, signal="fit"), x, y), *rows[1:]])
    with pytest.raises(ValueError):
        rixs.films([(meta, x, y + 1), *rows[1:]])
    with pytest.raises(ValueError, match="incomplete"):
        rixs.summarize({}, "f100")


def test_no_alignment_or_background_subtraction():
    x = np.linspace(17, 21, 500)
    y = rixs.profile(x, 18.8, 0.3, 2, rixs.FWHM)
    assert rixs.score(x, 4 * y, 18.8, 0.3, 2)["R"] < 1e-28
    assert rixs.score(x, 4 * y + 1, 18.8, 0.3, 2)["R"] > 0
    assert rixs.score(x, y, 19.1, 0.3, 2)["R"] > 0.1
    with pytest.raises(ValueError):
        rixs.score(x, y[::-1] - 1, 18.8, 0.3, 2)


def test_published_replay_state_and_scores():
    assert REPORT["script_sha256"] == hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    for case in ("f100", "pf100"):
        m = REPORT["ns100"][case]
        pole = m["intermediate"]
        assert pole["root_index"] == 1
        assert pole["stronger_than_other_satellite"]
        assert pole["f_large_component_LS"][0]["3P"] > 0.95
        assert pole["f_large_component_LS"][1]["3D"] > 0.95
        assert pole["resolvent_residual"] < 1e-9
        assert m["control_ratios"]["full_zero_width"] != pytest.approx(
            m["control_ratios"]["two_pole_zero_width"]
        )
        assert REPORT["convergence"][case]["passed"]
        for tag, (meta, x, y) in rixs.films(rixs.records()).items():
            row = REPORT["scans"][tag]
            assert meta == row["source"]
            replay = rixs.compare(m, x, y, *rixs.FILMS[tag][1:])
            for key in ("absolute", "conditioned_on_table_d1", "rejected_lowest_pole"):
                assert replay[key] == pytest.approx(row["scores"][case][key])
        assert rixs.summarize(REPORT["scans"], case) == pytest.approx(
            REPORT["summary"][case]
        )


@pytest.mark.xfail(
    strict=True,
    reason="La free-ion pole model misses absolute D1 and the transfer comparator",
)
def test_absolute_gate():
    assert rixs.summarize(REPORT["scans"], "pf100")["absolute_gate"]


def test_common_radial_spin_free_dipole_reaches_only_singlet_p():
    """A sign change in one jj path would mix triplet strength into this sum."""
    from atomx.angular.coefficients import reduced_C_jj

    f, d = [(100, 3), (100, -4)], [(4, 2), (4, -3)]
    basis = {key: ([1.0],) for key in [*f, *d]}
    dipole = {
        (p, h): reduced_C_jj(p[1], h[1], 1)
        for p in f
        for h in d
        if abs(abs(p[1]) - abs(h[1])) <= 1
    }
    assert rixs.ls_weights(basis, np.eye(1), dipole, 2, 1) == pytest.approx(
        {"1P": 6.0, "3P": 0.0, "3D": 0.0}, abs=1e-13
    )


def test_convergence_rejects_a_branch_change_with_stationary_energies():
    model = REPORT["ns100"]["pf100"]
    perturbed = dict(model, ratio=1.02 * model["ratio"])
    assert not rixs.convergence(model, [model, perturbed])["passed"]
