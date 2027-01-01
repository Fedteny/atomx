"""Controls for spurious core-hole mixing induced by orbital transport."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import block_diag

from docs.branch_physics import ce_ct_transport as transport


def test_core_block_preserves_genuine_components_and_degeneracy():
    rng = np.random.default_rng(151)

    def frame(n):
        return np.linalg.qr(rng.normal(size=(n, n)))[0]

    a, b = frame(13), frame(13)
    cross = np.eye(13)
    q = 0.13
    cross[7:9, 7:9] = [[np.cos(q), np.sin(q)], [-np.sin(q), np.cos(q)]]
    m = a @ cross @ b.T
    full, _ = transport.ce_ct_vib._polar(m)
    u, pc, qc = transport.protect(m, a, b)
    assert pc == pytest.approx(np.cos(q) ** 2)
    assert qc == pytest.approx(pc)
    np.testing.assert_allclose(u, a @ b.T, atol=1e-12, rtol=0)
    np.testing.assert_allclose(full, m, atol=1e-12, rtol=0)
    # A pre-existing coherent core component is never projected away.
    y = b[:, 8] * 0.9 + b[:, 7] * 0.25
    assert abs(a[:, 7] @ u @ y - 0.25) < 1e-12
    assert abs(a[:, 7] @ full @ y - 0.25) > 0.05
    revised = transport.protect(
        m, a @ block_diag(frame(8), frame(5)), b @ block_diag(frame(8), frame(5))
    )[0]
    np.testing.assert_allclose(revised, u, atol=1e-12, rtol=0)
    with pytest.raises(ValueError, match="unresolved"):
        transport._deep(np.eye(13))


def test_central_closed_shell_fock():
    rng = np.random.default_rng(19)
    # Independent full AO contractions with a noncanonical occupied frame.
    g = np.linalg.qr(rng.normal(size=(16, 16)))[0][:, :13]
    z = rng.normal(size=(16, 10, 16)) * 0.002
    z += z.transpose(2, 1, 0)
    h = np.diag([-20.0] * 8 + [-9.0] * 5)
    h = g @ h @ g.T
    v = np.einsum("iqj,kql->ijkl", z, z)
    d = g @ g.T
    f = h + 2 * np.einsum("ijkl,lk->ij", v, d) - np.einsum("iklj,kl->ij", v, d)
    u, e = transport._central(dict(ground=g, z=z, h=h))
    np.testing.assert_allclose((u * e) @ u.T, g.T @ f @ g, atol=1e-12, rtol=0)


def test_boundary_control_on_the_same_clamped_problem():
    p = Path(transport.__file__).resolve()
    record = json.loads(p.with_suffix(".json").read_bytes())
    for name, digest in record["sha256"].items():
        assert transport.ce_structure.sha(p.parents[2] / name) == digest
    prior = json.loads(p.with_name("ce_ct_vib.json").read_bytes())
    baseline = json.loads(p.with_name("ce_ct_quad.json").read_bytes())
    mix = json.loads(p.with_name("ce_ct_mix.json").read_bytes())
    assert record["wall_s"] > 0 and record["load_ok"] == (max(record["load"]) < 16)
    assert (
        record["observation"] == prior["observation"]
        and record["onset_eV"] == prior["onset_eV"]
    )
    for a, b, c, d in zip(
        record["results"],
        prior["results"],
        baseline["results"],
        mix["results"],
        strict=True,
    ):
        assert (
            a["constrained"] == b["constrained"] == c["constrained"] == d["constrained"]
        )
        assert a["vertical_eV"] == b["vertical_eV"]
        assert a["mass_me"] == b["mass_me"]
        assert a["slope_relative_error"] < 1e-3
        for fixed, old in zip(a["checks"], b["checks"], strict=True):
            assert fixed["curvature_Ha_bohr2"] == old["curvature_Ha_bohr2"]
            for pt, ref in zip(fixed["points"], old["points"], strict=True):
                assert pt["q_bohr"] == ref["q_bohr"]
                assert (
                    abs(pt["ground"]["energy_Ha"] - ref["ground"]["energy_Ha"]) < 1e-9
                )
                assert pt["ground"]["basis_sha256"] == ref["ground"]["basis_sha256"]
                assert pt["polarization"]["dipole_residual"] < 1e-10
                assert pt["core_boundary_Ha"][0] < -16 < pt["core_boundary_Ha"][1]
                assert pt["metric_error"] < 1e-9
                assert (
                    min(
                        pt["core_min_cos2"],
                        pt["outer_min_cos2"],
                        pt["virtual_min_cos2"],
                    )
                    > 0.5
                )
                assert pt["core_hole_norm_full"][1] > pt["core_hole_norm_blocks"][1]
                np.testing.assert_allclose(
                    pt["core_hole_norm_blocks"],
                    a["checks"][0]["points"][0]["core_hole_norm_blocks"],
                    atol=1e-12,
                    rtol=0,
                )
        quad = a["quadratic"]
        assert quad["relative_error"] < 1e-3
        assert (
            quad["gap_hessians_Ha_bohr2"][-1][0][0]
            < c["gap_hessians_Ha_bohr2"][-1][0][0]
        )
        calc = transport.ce_ct_quad._case(a, d)
        for name in ("energy_eV", "oscillator_strength"):
            np.testing.assert_allclose(
                quad["sticks"][name][:12], calc["sticks"][name][:12], atol=1e-10, rtol=0
            )
        assert quad["sticks"]["sum_f"] == pytest.approx(
            sum(quad["sticks"]["oscillator_strength"]), abs=1e-10
        )
